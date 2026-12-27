from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_DIR = Path(__file__).resolve().parents[2]


def load_registry_v2() -> Dict[str, Dict[str, Any]]:
    from audio_drama.config import registry_paths

    primary, detailed = registry_paths(_PROJECT_DIR)
    explicit = os.environ.get("SPEAKER_REGISTRY_V2_PATH", "").strip()
    path = detailed if explicit or detailed.is_file() else primary
    if not path.is_file():
        raise FileNotFoundError(f"未找到音色表 {path}，请设置 SPEAKER_REGISTRY_V2_PATH 或 SPEAKER_REGISTRY_PATH")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    registry = data.get("speaker_registry") if isinstance(data, dict) else None
    if not isinstance(registry, dict) or not registry or any(not k.strip() or not isinstance(v, dict) for k, v in registry.items()):
        raise ValueError(f"音色表缺失或为空，请检查 {path.name}")
    return registry


AGE_TO_NUM = {
    "child": 1, "teen": 2, "young_adult": 3,
    "adult": 4, "middle_aged": 4, "elderly": 5,
}


def _parse_age_band(raw: str) -> int:
    """将中文年龄表达（如 "72岁" "26岁" "中年" "老年"）映射为数值 (1-5)。"""
    import re
    raw_lower = raw.strip().lower()
    # 英文标签
    if raw_lower in AGE_TO_NUM:
        return AGE_TO_NUM[raw_lower]
    # 数值年龄
    m = re.search(r'(\d+)', raw)
    if m:
        age = int(m.group(1))
        if age < 13:
            return 1  # child
        elif age < 18:
            return 2  # teen
        elif age < 30:
            return 3  # young_adult
        elif age < 55:
            return 4  # adult / middle_aged
        else:
            return 5  # elderly
    # 中文标签
    if any(w in raw for w in ["童", "幼", "孩", "少"]):
        return 1 if "年" not in raw else 2
    if "青年" in raw or "年轻" in raw:
        return 3
    if "中年" in raw or "壮年" in raw:
        return 4
    if "老年" in raw or "老龄" in raw or "晚年" in raw:
        return 5
    return 3  # 默认年轻成年

PERSONALITY_TO_STYLE = {
    "温柔": {"warmth": 5}, "亲切": {"warmth": 5}, "热情": {"warmth": 5, "energy": 4},
    "慈祥": {"warmth": 5}, "乐于助人": {"warmth": 4},
    "冷漠": {"warmth": 1}, "孤傲": {"warmth": 1}, "严厉": {"warmth": 2},
    "自信": {"confidence": 5}, "坚定": {"confidence": 5}, "果敢": {"confidence": 5},
    "怯懦": {"confidence": 1}, "害羞": {"confidence": 2}, "犹豫": {"confidence": 1},
    "懦弱": {"confidence": 1},
    "沉稳": {"seriousness": 4, "energy": 2}, "严肃": {"seriousness": 5}, "认真": {"seriousness": 4},
    "活泼": {"seriousness": 1, "energy": 5}, "跳脱": {"seriousness": 1}, "调皮": {"seriousness": 1},
    "古灵精怪": {"seriousness": 1}, "幽默": {"seriousness": 2},
    "含蓄": {"emotion_range": 2}, "克制": {"emotion_range": 2}, "内向": {"emotion_range": 2},
    "外向": {"emotion_range": 4}, "夸张": {"emotion_range": 5}, "戏剧化": {"emotion_range": 5},
    "精力充沛": {"energy": 5},
    "慵懒": {"energy": 1}, "疲惫": {"energy": 1},
}


def character_to_target_vector(char, registry: Dict) -> Dict[str, float]:
    age_val = _parse_age_band(char.age_band)
    # 归一化 gender
    raw_gender = char.gender if char.gender else ""
    if raw_gender in ("男", "male", "M", "m"):
        gender = "male"
    elif raw_gender in ("女", "female", "F", "f"):
        gender = "female"
    else:
        gender = raw_gender.lower()

    styles = {"warmth": 3, "confidence": 3, "seriousness": 3,
               "emotion_range": 3, "energy": 3, "pitch": 3, "speech_rate": 3}

    pers = char.personality if char.personality else ""
    for keyword, mapping in PERSONALITY_TO_STYLE.items():
        if keyword in pers:
            for k, v in mapping.items():
                styles[k] = v

    occ = char.occupation_or_role if hasattr(char, 'occupation_or_role') else ""
    if "老板" in occ or "领导" in occ:
        styles["confidence"] = max(styles["confidence"], 4)
    if "学生" in occ:
        styles["energy"] = max(styles["energy"], 3)
    if "老人" in occ or "退休" in occ:
        styles["energy"] = min(styles["energy"], 2)
        styles["speech_rate"] = min(styles["speech_rate"], 2)

    return {
        "gender": gender,
        "age_group": age_val,
        "warmth": styles["warmth"],
        "confidence": styles["confidence"],
        "seriousness": styles["seriousness"],
        "emotion_range": styles["emotion_range"],
        "energy": styles["energy"],
        "pitch": styles["pitch"],
        "speech_rate": styles["speech_rate"],
    }


def speaker_to_vector(speaker_info: Dict) -> Dict[str, float]:
    style = speaker_info.get("style", {})
    acoustic = speaker_info.get("acoustic", {})
    return {
        "gender": speaker_info.get("gender", "unknown"),
        "age_group": style.get("age_group", 3),
        "warmth": style.get("warmth", 3),
        "confidence": style.get("confidence", 3),
        "seriousness": style.get("seriousness", 3),
        "emotion_range": style.get("emotion_range", 3),
        "energy": acoustic.get("energy", 3),
        "pitch": acoustic.get("pitch", 3),
        "speech_rate": acoustic.get("speech_rate", 3),
    }


FEATURE_WEIGHTS = {
    "age_group": 0.20,
    "warmth": 0.18,
    "confidence": 0.15,
    "seriousness": 0.12,
    "emotion_range": 0.10,
    "energy": 0.10,
    "pitch": 0.08,
    "speech_rate": 0.07,
}

TOP_K = 5


def _cosine_sim(a: Dict[str, float], b: Dict[str, float],
                weights: Dict[str, float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for key, w in weights.items():
        va = a.get(key, 3)
        vb = b.get(key, 3)
        dot += w * va * vb
        norm_a += w * va * va
        norm_b += w * vb * vb
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a ** 0.5 * norm_b ** 0.5)


def match_speaker(
    target: Dict[str, float],
    registry: Dict[str, Dict],
    exclude: set,
    mode: str = "intelligent",
    return_log: bool = False,
    rng=None,
) -> Tuple[Optional[str], Optional[Dict]]:
    chooser = rng or random
    candidates = {
        sid: info for sid, info in registry.items()
        if sid not in exclude
    }

    if not candidates:
        return (None, None) if return_log else None

    if mode == "fixed":
        sid = "aishell3_ssb0261" if "aishell3_ssb0261" in candidates else next(iter(candidates))
        return (sid, _make_log(sid, None, mode)) if return_log else sid

    if mode == "random":
        sid = chooser.choice(list(candidates.keys()))
        return (sid, _make_log(sid, None, mode)) if return_log else sid

    if mode == "gender_only":
        target_gender = target.get("gender", "unknown")
        same_gender = {
            sid: info for sid, info in candidates.items()
            if info.get("gender", "") == target_gender
        }
        pool = same_gender if same_gender else candidates
        sid = chooser.choice(list(pool.keys()))
        return (sid, _make_log(sid, None, mode)) if return_log else sid

    target_gender = target.get("gender", "unknown")

    same_gender = {
        sid: info for sid, info in candidates.items()
        if info.get("gender", "") == target_gender
    }

    if not same_gender:
        same_gender = dict(candidates)

    scored = []
    for sid, info in same_gender.items():
        vec = speaker_to_vector(info)
        score = _cosine_sim(target, vec, FEATURE_WEIGHTS)
        scored.append((sid, score))

    scored.sort(key=lambda x: -x[1])

    top = scored[:min(TOP_K, len(scored))]
    selected = chooser.choice(top)[0]

    top1_sid = scored[0][0] if scored else None

    if return_log:
        log = _make_log(selected, top1_sid, mode, scored, TOP_K)
        return selected, log
    return selected


def _make_log(selected: Optional[str], top1: Optional[str],
              mode: str, scored: Optional[List] = None,
              top_k: int = TOP_K) -> Dict:
    log: Dict[str, Any] = {
        "mode": mode,
        "selected": selected,
        "top1": top1,
    }
    if scored is not None:
        top_list = scored[:min(top_k, len(scored))]
        log["topk_candidates"] = [s[0] for s in top_list]
        log["topk_scores"] = [round(s[1], 4) for s in top_list]
        log["top1_score"] = round(top_list[0][1], 4) if top_list else None
        log["selected_is_top1"] = (selected == top1) if top1 else None
    return log


def bind_voices_v2(
    characters,
    voice_map: Optional[Dict[str, str]] = None,
    *,
    match_mode: str = "intelligent",
    return_log: bool = False,
    registry=None,
):
    from audio_drama.voice_binder import check_voice_map, narrator_key
    registry = load_registry_v2() if registry is None else registry
    check_voice_map(voice_map, registry)
    voice_map = voice_map or {}
    result = dict(voice_map)
    used = set(result.values())
    match_log = {}

    rng = random.Random(42)

    for char in characters:
        if char.name in result:
            continue

        target = character_to_target_vector(char, registry)
        excluded = set() if match_mode == "fixed" else used
        if return_log:
            speaker, log = match_speaker(target, registry, excluded, mode=match_mode, rng=rng, return_log=True)
            if log:
                log["target_vector"] = target
                log["char_name"] = char.name
                match_log[char.name] = log
        else:
            speaker = match_speaker(target, registry, excluded, mode=match_mode, rng=rng)

        if speaker is None:
            raise ValueError(f"可用音色不足，请为 {char.name} 添加音色或明确指定共用的音色")
        result[char.name] = speaker
        used.add(speaker)

    if "narrator" not in result:
        result["narrator"] = narrator_key(registry, used)
    if return_log:
        return result, match_log
    return result
