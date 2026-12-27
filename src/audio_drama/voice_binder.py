from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from dialogue.Voice_Prompt import llm_chat, load_model_and_tokenizer
from .generator import CharacterSpec
from .config import Config


def load_registry() -> Dict[str, Dict[str, Any]]:
    cfg = Config()
    path = cfg.SPEAKER_REGISTRY_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(f"未找到音色表 {path}，请设置 SPEAKER_REGISTRY_PATH")
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    reg = data.get("speaker_registry") if isinstance(data, dict) else None
    if (
        not isinstance(reg, dict)
        or not reg
        or any(not k.strip() or not isinstance(v, dict) for k, v in reg.items())
    ):
        raise ValueError(f"speaker_registry 为空或格式错误，请检查 {path}")
    return reg


def get_registry_descriptions(registry: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    return {key: entry.get("desc", key) for key, entry in registry.items()}


VOICE_BINDER_SYSTEM_PROMPT = """你是一个配音选角导演。
任务：根据角色画像和可用音色库，为每个角色选择最匹配的 voice_type。

硬性规则：
1. 只输出一个 JSON 对象，不要输出任何解释、Markdown 围栏、注释、思考过程。
2. JSON 键为角色主名称，值必须是下面列出的 voice_type 之一。
3. narrator（旁白）也只能从可用音色中选择，优先选未占用的旁白音色。
4. 选角依据：性别匹配度 > 年龄匹配度 > 性格匹配度。
5. 两个不同角色不能选同一个 voice_type（narrator 除外）。
6. 如果可选音色不够，优先保证主角的匹配度，配角选次优。

只输出 JSON，不要任何其它内容。"""


def _build_binder_message(
    characters: List[CharacterSpec],
    registry_descs: Dict[str, str],
    voice_map: Optional[Dict[str, str]] = None,
) -> str:
    voice_map = voice_map or {}

    char_lines = []
    for c in characters:
        mapped = voice_map.get(c.name, "")
        mapped_str = f" [用户指定: {mapped}]" if mapped else ""
        char_lines.append(
            f"- {c.name}: {c.gender}, {c.age_band}, "
            f"性格: {c.personality}, 身份: {c.occupation_or_role}{mapped_str}"
        )

    voice_lines = [f"- {key}: {desc}" for key, desc in registry_descs.items()]

    assigned = set(voice_map.values())
    if assigned:
        voice_lines.append("")
        voice_lines.append("以下音色已被占用（不能再用）：")
        for v in assigned:
            voice_lines.append(f"- {v}")

    prompt_parts = [
        "【角色画像】",
        "\n".join(char_lines),
        "",
        "【可用音色库】",
        "\n".join(voice_lines),
        "",
        "【用户指定映射（必须遵守）】",
        json.dumps(voice_map, ensure_ascii=False) if voice_map else "{}",
        "",
        "请为每个角色选择最匹配的 voice_type，保留用户指定的映射。",
    ]

    return "\n".join(prompt_parts)


def _parse_binder_response(text: str) -> Dict[str, str]:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", t, re.IGNORECASE)
    if m:
        t = m.group(1).strip()

    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass

    depth = 0
    start = -1
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                chunk = t[start : i + 1]
                try:
                    return json.loads(chunk)
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"无法从 LLM 输出解析音色绑定 JSON: {text[:200]}")


def _parse_aishell_id(voice_id: str) -> Optional[int]:
    m = re.search(r"ssb(\d+)", voice_id, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _aishell_gender(voice_id: str) -> str:
    num = _parse_aishell_id(voice_id)
    if num is None:
        return "unknown"
    if num <= 300:
        return "male"
    elif num <= 600:
        return "female"
    return "male"


def _aishell_age_rank(voice_id: str) -> int:
    num = _parse_aishell_id(voice_id)
    if num is None:
        return 999
    if num <= 300:
        return num
    elif num <= 600:
        return num - 300
    return num - 600


def _rank_age_match(voice_id: str, target_age_band: str) -> float:
    rank = _aishell_age_rank(voice_id)
    age_ranges = {
        "child": (1, 30),
        "teen": (30, 60),
        "young_adult": (60, 100),
        "adult": (100, 170),
        "middle_aged": (170, 230),
        "elderly": (230, 300),
    }
    lo, hi = age_ranges.get(target_age_band, (0, 300))
    mid = (lo + hi) / 2
    dist = abs(rank - mid)
    return 1.0 - min(dist / 150.0, 1.0)


def check_voice_map(voice_map, registry):
    if voice_map is not None and not isinstance(voice_map, dict):
        raise ValueError("音色映射需要按角色名索引")
    for name, key in (voice_map or {}).items():
        if not isinstance(key, str) or key not in registry:
            raise ValueError(f"角色 {name} 指定的音色 {key} 不在当前音色表中")


def narrator_key(voices, used=()):
    """An absent narrator preference never creates a table-external voice ID."""
    free = [key for key in voices if key not in used] or list(voices)
    if not free:
        raise ValueError("音色表为空，无法选择旁白")
    for key in ("aishell3_ssb0261", "narrator", "auto_narrator"):
        if key in free:
            return key
    for key in free:
        if "narrat" in key.lower() or "旁白" in key or "旁白" in str(voices[key].get("desc", "")):
            return key
    return free[0]


def _gender(value):
    raw = (value or "").strip().lower()
    if raw in {"m", "男", "男声", "男性", "male"}:
        return "male"
    if raw in {"f", "女", "女声", "女性", "female"}:
        return "female"
    return "unknown"


def _get_voice_gender(key, registry):
    entry = registry[key]
    gender = _gender(entry.get("gender"))
    if gender != "unknown":
        return gender
    desc = str(entry.get("desc", "")).lower()
    if any(term in desc for term in ("女性", "女声", "female")):
        return "female"
    if any(term in desc for term in ("男性", "男声", "male")):
        return "male"
    return _aishell_gender(key)


def _complete_cast(characters, registry, assigned, suggestions):
    result = dict(assigned)
    # Reserve valid suggestions first so a missing early role cannot steal a later choice.
    for actor in characters:
        key = suggestions.get(actor.name)
        if (
            actor.name in result
            or not isinstance(key, str)
            or key not in registry
            or key in result.values()
        ):
            continue
        wanted = _gender(actor.gender)
        if wanted != "unknown" and _get_voice_gender(key, registry) not in (wanted, "unknown"):
            if any(_get_voice_gender(k, registry) == wanted and k not in result.values() for k in registry):
                continue
        result[actor.name] = key

    missing = [actor for actor in characters if actor.name not in result]
    free = [k for k in registry if k not in result.values()]
    if "narrator" not in result and len(free) > len(missing):
        choice = suggestions.get("narrator")
        if not isinstance(choice, str) or choice not in free:
            choice = narrator_key(registry, set(result.values()))
        result["narrator"] = choice
        free.remove(choice)
    for actor in missing:
        if not free:
            raise ValueError(f"可用音色不足，请为 {actor.name} 添加音色或明确指定共用的音色")
        wanted = _gender(actor.gender)

        def priority(key):
            gender = _get_voice_gender(key, registry)
            match = 2 if gender == wanted else 1 if gender == "unknown" else 0
            return match, _rank_age_match(key, actor.age_band)

        key = max(free, key=priority)
        result[actor.name] = key
        free.remove(key)
    if "narrator" not in result:
        result["narrator"] = narrator_key(registry, set(result.values()))
    return result


def bind_voices(
    characters: List[CharacterSpec],
    voice_map: Optional[Dict[str, str]] = None,
    *,
    use_llm: bool = True,
    registry=None,
) -> Dict[str, str]:
    bank = load_registry() if registry is None else registry
    check_voice_map(voice_map, bank)
    assigned = voice_map or {}
    suggestions = {}
    if use_llm and any(c.name not in assigned for c in characters):
        try:
            model, tokenizer = load_model_and_tokenizer()
            messages = [
                {"role": "system", "content": VOICE_BINDER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_binder_message(characters, get_registry_descriptions(bank), assigned),
                },
            ]
            _, content = llm_chat(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                max_new_tokens=1024,
                enable_thinking=True,
            )
            parsed = _parse_binder_response(content)
            if isinstance(parsed, dict):
                suggestions = parsed
        except Exception as exc:
            print(f"[Voice Binder] 模型选声失败（{type(exc).__name__}），使用当前音色表的规则匹配")
    return _complete_cast(characters, bank, assigned, suggestions)
