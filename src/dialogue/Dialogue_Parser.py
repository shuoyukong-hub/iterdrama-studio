"""
使用本地 Qwen3 模型，完成小说文本的三层 LLM 处理。

目标：
1. 第一层：将 OCR 后的文本解析为结构化片段。
2. 第二层：对单条 dialogue / narration 做语义理解。
3. 第三层：建立角色音色库，并按 Plan A 绑定固定 speaker。
4. 尽量保持原文顺序与措辞，不做无关改写。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

try:
    import torch
except ImportError:
    torch = None

if __package__:
    from .Voice_Prompt import llm_chat, load_model_and_tokenizer, split_thinking_and_answer
else:
    from Voice_Prompt import llm_chat, load_model_and_tokenizer, split_thinking_and_answer

FASTER_QWEN3_TTS_REPO = os.environ.get(
    "FASTER_QWEN3_TTS_REPO",
    "",
).strip()

if FASTER_QWEN3_TTS_REPO and os.path.isdir(FASTER_QWEN3_TTS_REPO):
    if FASTER_QWEN3_TTS_REPO not in sys.path:
        sys.path.insert(0, FASTER_QWEN3_TTS_REPO)

try:
    from faster_qwen3_tts import FasterQwen3TTS  # type: ignore
except ImportError:
    FasterQwen3TTS = None

MODEL_LOAD_PATH = os.environ.get("VOICE_PROMPT_MODEL_DIR", "").strip()

TTS_CLONE_MODEL_DIR = os.environ.get(
    "TTS_CLONE_MODEL_DIR",
    "",
).strip()
TTS_CLONE_LANGUAGE = os.environ.get("TTS_CLONE_LANGUAGE", "Chinese").strip() or "Chinese"
TTS_CLONE_CHUNK_SIZE = int(os.environ.get("TTS_CLONE_CHUNK_SIZE", "8"))
DEFAULT_INPUT_TXT_PATH = os.environ.get("DIALOGUE_PARSER_INPUT_TXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "input.txt")).strip() or "input.txt"

# speaker registry：每个 voice_type 对应一份参考音频与转写，用于 Qwen3-TTS Base 克隆。
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
_REGISTRY_CANDIDATES = [
    os.environ.get("SPEAKER_REGISTRY_PATH", "").strip(),
    os.path.join(_THIS_DIR, "speaker_registry.json"),
    os.path.join(_PROJECT_DIR, "configs", "speaker_registry.json"),
]


def _resolve_registry_path() -> str:
    if _REGISTRY_CANDIDATES[0]:
        return os.path.abspath(os.path.expanduser(_REGISTRY_CANDIDATES[0]))
    for candidate in _REGISTRY_CANDIDATES[1:]:
        if candidate and os.path.isfile(candidate):
            return candidate
    return _REGISTRY_CANDIDATES[1]


SPEAKER_REGISTRY_PATH = _resolve_registry_path()


def load_speaker_registry(path: str = SPEAKER_REGISTRY_PATH) -> Dict[str, Dict[str, Any]]:
    """从 JSON 读取 speaker_registry，返回 {voice_type: {ref_audio, transcript, desc, ...}}。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"未找到音色表 {path}，请设置 SPEAKER_REGISTRY_PATH")
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    registry = data.get("speaker_registry") if isinstance(data, dict) else None
    if not isinstance(registry, dict) or not registry:
        raise ValueError(f"speaker_registry 为空或格式错误: {path}")
    return registry


# 启动时即加载一次；LLM 仅从这些 key 中选择 voice_type。
SPEAKER_REGISTRY: Dict[str, Dict[str, Any]] = load_speaker_registry()

# VOICE_DB：voice_type → 角色简短描述，供 LLM 选择时参考。
VOICE_DB: Dict[str, str] = {
    key: str(entry.get("desc", "")).strip() or key
    for key, entry in SPEAKER_REGISTRY.items()
}


SYSTEM_PROMPT = """你是一个严谨的小说文本分段器。
任务：把输入的小说 / 脚本 / OCR 文本，按原始顺序切成结构化片段，输出单个 JSON 数组。

分类定义：
- dialogue：角色说出来、被双引号 / 书名号 / 破折号等明确引述的台词。
- narration：其它一切，包括叙述、动作、环境描写、心理描写、旁白、情景说明、场景交代等。
  narration 的 speaker 永远固定写为 "narrator"。

硬性规则（必须严格遵守）：
1. 只输出一个 JSON 数组，不要输出任何解释、Markdown 围栏、注释、思考过程。
2. 每个元素必须是对象，且仅包含三个键：
   - type：只能是 "dialogue" 或 "narration"
   - speaker：字符串
   - text：该片段对应的原文
3. 片段顺序必须与输入文本一致。
4. 尽量保留原文，不扩写、不总结、不改写语义；不要把多行合成一行。
5. 一句话里同时有叙述 + 对白时，必须拆成多段，叙述走 narration，对白走 dialogue。

说话人归一化（重要）：
6. 整份文本中，同一个人无论被称作 "李明" / "他" / "那个男人" / "老李"，都必须归一到同一个主名称（取全文中最明确、最常用的那个，比如 "李明"）。
7. 只有在绝对无法判断是谁时，才用 "unknown"；"unknown" 不是默认值，而是最后兜底。
8. 不要把同一个角色识别成多个名字，也不要把多个不同的角色合并成同一个名字。
9. narration 的 speaker 必须是 "narrator"，不能写成某个角色名。

【说话人 vs 呼语 - 最常见错误】
10. 呼语（对话里用来叫对方的称呼，例如 "周叔"、"妈妈"、"老师"、"李哥"）不是说话人。被叫的那个人通常不是说话人本人。
11. 判定 speaker 必须从前后 narration 的线索里推断（例如 "她低声说"、"李明抬头道"、"老周头也不抬"），不要看对话文本里出现了谁的名字。
12. 如果当前对白前后没有足够线索，优先使用最近一次已确定的说话人；仍无法判断时才用 "unknown"。

示例（不要把这些抄进输出，仅作参考）：
- 例 1：
  原文： 我提着鞋走过去，说："周叔，又忙呢？帮我看看这双鞋，开胶了。"
  正确片段：
    { "type": "narration", "speaker": "narrator", "text": "我提着鞋走过去，说：" }
    { "type": "dialogue", "speaker": "我", "text": "周叔，又忙呢？帮我看看这双鞋，开胶了。" }
  错误示范（不要这样做）：把 "周叔" 当成 speaker。

- 例 2：
  原文： "妈妈，我回来了。" 她一边脱鞋一边喊。
  正确片段：
    { "type": "dialogue", "speaker": "她", "text": "妈妈，我回来了。" }
    { "type": "narration", "speaker": "narrator", "text": "她一边脱鞋一边喊。" }
  错误示范：把 "妈妈" 当成 speaker。

- 例 3：
  原文： 老周头也不抬：这鞋底磨得厉害啊，得换底。
  正确片段：
    { "type": "narration", "speaker": "narrator", "text": "老周头也不抬：" }
    { "type": "dialogue", "speaker": "老周", "text": "这鞋底磨得厉害啊，得换底。" }

自检一遍再输出：
- 角色名是否归一化一致？
- narration 是否真是描写而不是对白？
- dialogue 是否确实有人说话？
- speaker 不是呼语（不是被叫的那个人）？
"""

SEMANTIC_SYSTEM_PROMPT = """你是一个台词与叙述语义分析器。
你的任务是分析单条 dialogue 或 narration 应该“怎么说”，输出后续 Voice Prompt Engine 可直接使用的语义结果。

输入会提供：
1. segment_type：dialogue 或 narration
2. speaker：角色名或 narrator
3. text：当前这条文本
4. previous_context：前文窗口
5. next_context：后文窗口

输出要求：
1. 只输出一个 JSON 对象，不要输出多余说明、Markdown 围栏或注释。
2. JSON 键必须且只能包含以下字段：
   - emotion：主情绪标签字符串
   - emotion_intensity：0.0 到 1.0 之间的浮点数
   - speech_rate：只能为 slow / normal / fast
   - tone：简短描述语气，例如“强压悲伤的质问”“平静叙述”“急促紧张”
   - context_note：给配音师或后续 TTS 的简短提示
3. dialogue 要分析角色真实情绪、说话节奏与语气。
4. narration 不强调角色个人情绪，但要体现叙述氛围、节奏和场景张力。
5. 若信息不足，请给出保守且合理的判断，不要留空。
"""

VOICE_PROFILE_SYSTEM_PROMPT = """你是一个角色声音档案设计器。
你的任务是根据角色名、别名、台词样本与上下文描述，为该角色生成稳定、可复用的声音档案草稿，用于 Plan A 预设音色库绑定。

输出要求：
1. 只输出一个 JSON 对象，不要输出多余说明、Markdown 围栏或注释。
2. JSON 键必须且只能包含以下字段：
   - character_id：角色主名称
   - aliases：角色别名数组
   - voice_profile：对象，且只能包含以下字段：
       - gender：male / female / unknown
       - age_feel：如 child / teen / 20s / 30s / middle_aged / elderly / unknown
       - base_pitch：low / mid / high
       - tempo：measured / normal / brisk
       - personality_tags：字符串数组，数量 2 到 5 个
3. 输出应偏稳定设定，而不是当前一句台词的临时情绪。
4. 若信息不足，使用保守值，不要留空。
"""

def build_voice_type_system_prompt(
    allowed_keys: Optional[List[str]] = None,
    forbidden_keys: Optional[List[str]] = None,
) -> str:
    """根据 speaker_registry 动态生成 voice_type 选择 prompt。

    - allowed_keys：当前允许选择的 voice_type 列表（可做去重：已被占用的标签会被排除）。
    - forbidden_keys：明确禁用的 voice_type 列表，写入 prompt 让 LLM 避开。
    """
    if allowed_keys is None:
        allowed_keys = list(VOICE_DB.keys())
    forbidden_keys = forbidden_keys or []

    lines = [
        "你是一个严格的角色音色标签选择器。",
        "任务：为一个小说角色，从下面给定的 voice_type 标签库中选出最贴合的 1 个。",
        "",
        "可选标签（key 即 voice_type，描述仅供参考，必须选中精确匹配的 key）：",
    ]
    for key in allowed_keys:
        desc = VOICE_DB.get(key, key)
        lines.append(f"- {key}：{desc}")
    if forbidden_keys:
        lines.append("")
        lines.append("以下标签已被其他角色占用，禁止再次选择：")
        for key in forbidden_keys:
            lines.append(f"- {key}")
    lines += [
        "",
        "硬性规则：",
        "1. 只输出一个 JSON 对象，不要输出解释、Markdown 围栏、注释或思考过程。",
        "2. JSON 键必须且只能包含：",
        "   - role：角色名称（保持输入给你的那个名字）",
        "   - voice_type：必须完全等于上面某一个未被占用的 key",
        "3. 不要输出 pitch / speed / emotion / voice_prompt 等额外参数。",
        "4. 每个 voice_type 可分配给合适的角色（包括旁白 narrator），由系统负责唯一性控制。",
        "5. 两个明显不同的角色不允许共享同一个 voice_type。",
        "6. 优先根据角色的性别、年龄、性格选择；不要盲目套用 narrator 或 male_young。",
        "",
        "只输出 JSON，不要任何其它内容。",
    ]
    return "\n".join(lines)


VOICE_TYPE_SYSTEM_PROMPT = build_voice_type_system_prompt()


CHARACTER_PROFILE_SYSTEM_PROMPT = """你是一个小说角色画像分析师。
任务：通读全文与已解析好的对话 / 叙述片段，为每一个在对话中出现过的真实角色以及旁白（narrator）输出一份稳定的画像。

硬性规则：
1. 只输出一个 JSON 数组，不要输出解释、Markdown 围栏、注释或思考过程。
2. 数组中每个元素必须是对象，且仅包含以下键：
   - character_id：角色主名称（要和输入里的候选名字一一对应）
   - aliases：角色别名数组（例如 "他 / 老X / X哥 / X叔"）
   - gender：male | female | unknown
   - age_band：child | teen | young_adult | adult | middle_aged | elderly | unknown
   - personality：简短的性格描述（如 "沉稳朴实 / 活泼跳脱 / 冷静克制"）
   - occupation_or_role：社会身份或在故事中的角色（如 "修鞋匠 / 学生 / 老师"，未知写 "unknown"）
   - typical_tone：典型语气（如 "温和磁性 / 调皮戏谑 / 冷峻权威"）
   - speech_rate_pref：slow | normal | fast
   - evidence：一两句引用自原文（可带位置 / 索引）说明判断依据
3. 只为"真实会说话的角色"以及旁白（narrator）生成画像。
4. 如果同一个人有多个称呼（他 / 老X / X叔 / 小名 / 全名），归并到同一个 character_id，其余放进 aliases。
5. 如果信息不足，用保守值（例如 gender=unknown、age_band=unknown），不要胡乱编造。
6. 画像要稳定 / 可复用，不要掺入当前某一句的临时情绪。

输出前自检：
- 是否为每个候选角色都生成了一条画像？
- character_id 是否就是候选角色名字（归一化后）？
- evidence 是否引自原文，而不是凭空造？
"""


@dataclass
class CharacterProfile:
    """一个角色的稳定画像（全书级别）。"""

    character_id: str
    aliases: List[str]
    gender: str
    age_band: str
    personality: str
    occupation_or_role: str
    typical_tone: str
    speech_rate_pref: str
    evidence: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterProfile":
        def _s(key: str, default: str = "unknown") -> str:
            v = data.get(key, default)
            return str(v).strip() if v is not None else default

        aliases_raw = data.get("aliases", [])
        if not isinstance(aliases_raw, list):
            aliases_raw = []
        aliases = [str(a).strip() for a in aliases_raw if str(a).strip()]

        gender = _s("gender", "unknown")
        if gender not in {"male", "female", "unknown"}:
            gender = "unknown"
        age_band = _s("age_band", "unknown")
        if age_band not in {"child", "teen", "young_adult", "adult", "middle_aged", "elderly", "unknown"}:
            age_band = "unknown"
        speech_rate_pref = _s("speech_rate_pref", "normal")
        if speech_rate_pref not in {"slow", "normal", "fast"}:
            speech_rate_pref = "normal"

        character_id = _s("character_id", "")
        if not character_id:
            raise ValueError("character_id 不能为空")

        return cls(
            character_id=character_id,
            aliases=aliases,
            gender=gender,
            age_band=age_band,
            personality=_s("personality", ""),
            occupation_or_role=_s("occupation_or_role", "unknown"),
            typical_tone=_s("typical_tone", ""),
            speech_rate_pref=speech_rate_pref,
            evidence=_s("evidence", ""),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "character_id": self.character_id,
            "aliases": self.aliases,
            "gender": self.gender,
            "age_band": self.age_band,
            "personality": self.personality,
            "occupation_or_role": self.occupation_or_role,
            "typical_tone": self.typical_tone,
            "speech_rate_pref": self.speech_rate_pref,
            "evidence": self.evidence,
        }


@dataclass
class ParsedSegment:
    """单个解析片段。"""

    type: str
    speaker: str
    text: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedSegment":
        seg_type = str(data["type"]).strip()
        speaker = str(data["speaker"]).strip()
        text = str(data["text"]).strip()
        if seg_type not in {"dialogue", "narration"}:
            raise ValueError(f"不支持的片段类型: {seg_type}")
        if not speaker:
            raise ValueError("speaker 不能为空")
        if not text:
            raise ValueError("text 不能为空")
        return cls(type=seg_type, speaker=speaker, text=text)

    def as_dict(self) -> Dict[str, str]:
        return {
            "type": self.type,
            "speaker": self.speaker,
            "text": self.text,
        }


@dataclass
class SemanticAnalysisResult:
    """单条 dialogue / narration 的语义分析结果。"""

    emotion: str
    emotion_intensity: float
    speech_rate: str
    tone: str
    context_note: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticAnalysisResult":
        emotion = str(data["emotion"]).strip()
        emotion_intensity = float(data["emotion_intensity"])
        speech_rate = str(data["speech_rate"]).strip()
        tone = str(data["tone"]).strip()
        context_note = str(data["context_note"]).strip()

        if not emotion:
            raise ValueError("emotion 不能为空")
        if not 0.0 <= emotion_intensity <= 1.0:
            raise ValueError("emotion_intensity 必须在 0.0 到 1.0 之间")
        if speech_rate not in {"slow", "normal", "fast"}:
            raise ValueError(f"speech_rate 非法: {speech_rate}")
        if not tone:
            raise ValueError("tone 不能为空")
        if not context_note:
            raise ValueError("context_note 不能为空")

        return cls(
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            speech_rate=speech_rate,
            tone=tone,
            context_note=context_note,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion,
            "emotion_intensity": self.emotion_intensity,
            "speech_rate": self.speech_rate,
            "tone": self.tone,
            "context_note": self.context_note,
        }


@dataclass
class VoiceProfile:
    """角色基础音色档案。"""

    gender: str
    age_feel: str
    base_pitch: str
    tempo: str
    personality_tags: List[str]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceProfile":
        gender = str(data["gender"]).strip()
        age_feel = str(data["age_feel"]).strip()
        base_pitch = str(data["base_pitch"]).strip()
        tempo = str(data["tempo"]).strip()
        personality_tags = data["personality_tags"]

        if gender not in {"male", "female", "unknown"}:
            raise ValueError(f"gender 非法: {gender}")
        if not age_feel:
            raise ValueError("age_feel 不能为空")
        if base_pitch not in {"low", "mid", "high"}:
            raise ValueError(f"base_pitch 非法: {base_pitch}")
        if tempo not in {"measured", "normal", "brisk"}:
            raise ValueError(f"tempo 非法: {tempo}")
        if not isinstance(personality_tags, list) or not personality_tags:
            raise ValueError("personality_tags 必须为非空数组")

        cleaned_tags = [str(tag).strip() for tag in personality_tags if str(tag).strip()]
        if not cleaned_tags:
            raise ValueError("personality_tags 不能为空")

        return cls(
            gender=gender,
            age_feel=age_feel,
            base_pitch=base_pitch,
            tempo=tempo,
            personality_tags=cleaned_tags,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "gender": self.gender,
            "age_feel": self.age_feel,
            "base_pitch": self.base_pitch,
            "tempo": self.tempo,
            "personality_tags": self.personality_tags,
        }


@dataclass
class CharacterVoiceEntry:
    """VoiceDesign 角色音色库条目。"""

    character_id: str
    aliases: List[str]
    voice_profile: VoiceProfile
    voice_prompt: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterVoiceEntry":
        character_id = str(data["character_id"]).strip()
        aliases = data["aliases"]
        voice_prompt = str(data["voice_prompt"]).strip()

        if not character_id:
            raise ValueError("character_id 不能为空")
        if not isinstance(aliases, list):
            raise ValueError("aliases 必须为数组")
        cleaned_aliases = [str(alias).strip() for alias in aliases if str(alias).strip()]
        if not voice_prompt:
            raise ValueError("voice_prompt 不能为空")

        return cls(
            character_id=character_id,
            aliases=cleaned_aliases,
            voice_profile=VoiceProfile.from_dict(data["voice_profile"]),
            voice_prompt=voice_prompt,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "character_id": self.character_id,
            "aliases": self.aliases,
            "voice_profile": self.voice_profile.as_dict(),
            "voice_prompt": self.voice_prompt,
        }


@dataclass
class VoiceTypeSelection:
    """LLM 为角色选择的 VoiceDesign 音色标签。"""

    role: str
    voice_type: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceTypeSelection":
        role = str(data["role"]).strip()
        voice_type = str(data["voice_type"]).strip()
        if not role:
            raise ValueError("role 不能为空")
        if voice_type not in VOICE_DB:
            raise ValueError(f"voice_type 非法: {voice_type}")
        return cls(role=role, voice_type=voice_type)

    def as_dict(self) -> Dict[str, str]:
        return {
            "role": self.role,
            "voice_type": self.voice_type,
        }


@dataclass
class HybridVoiceIdentity:
    """VoiceDesign 标签映射结果与最终 instruct 的融合输出。"""

    role: str
    voice_type: str
    voice_prompt: str
    instruct: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "voice_type": self.voice_type,
            "voice_prompt": self.voice_prompt,
            "instruct": self.instruct,
        }


@dataclass
class VoiceDesignSynthesisResult:
    """Qwen3-TTS VoiceDesign 合成结果。"""

    sample_rate: int
    full_audio_path: str
    total_samples: int
    ttfa_ms: float
    full_generation_s: float
    audio_duration_s: float
    rtf: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "full_audio_path": self.full_audio_path,
            "total_samples": self.total_samples,
            "ttfa_ms": self.ttfa_ms,
            "full_generation_s": self.full_generation_s,
            "audio_duration_s": self.audio_duration_s,
            "rtf": self.rtf,
        }


def build_user_message(ocr_text: str, previous_context: str = "") -> str:
    """组装用户输入，允许附带上文窗口帮助指代消解。"""
    context_block = previous_context.strip()
    if not context_block:
        context_block = "（无）"

    return f"""【上文窗口】
{context_block}

【待解析原文】
{ocr_text.strip()}

请严格按 SYSTEM 要求输出单一 JSON 数组。"""


def _strip_code_fence(text: str) -> str:
    """去掉常见的 ```json ... ``` 包裹。"""
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", stripped, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_json_structure(
    text: str,
    opening_char: str,
    closing_char: str,
    expected_type: type,
) -> Optional[str]:
    """按目标 JSON 结构类型提取首个完整的对象或数组。"""
    if not text:
        return None

    candidate = _strip_code_fence(text)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, expected_type):
            return candidate
    except json.JSONDecodeError:
        pass

    start = -1
    depth = 0
    in_string = False
    escape = False

    for idx, ch in enumerate(candidate):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == opening_char:
            if depth == 0:
                start = idx
            depth += 1
        elif ch == closing_char and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                chunk = candidate[start : idx + 1]
                try:
                    parsed = json.loads(chunk)
                    if isinstance(parsed, expected_type):
                        return chunk
                except json.JSONDecodeError:
                    continue
    return None


def extract_json_object(text: str) -> Optional[str]:
    """尽量从模型输出中提取首个完整 JSON 对象。"""
    return _extract_json_structure(text, "{", "}", dict)


def extract_json_array(text: str) -> Optional[str]:
    """尽量从模型输出中提取首个完整 JSON 数组。"""
    return _extract_json_structure(text, "[", "]", list)


def _summarize_text_for_error(text: str, limit: int = 120) -> str:
    """压缩长文本，便于放入异常信息中定位问题。"""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


def load_text_from_file(path: str) -> str:
    """从 txt 文件读取文本内容。"""
    file_path = path.strip()
    if not file_path:
        raise ValueError("输入 txt 路径不能为空")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"未找到输入 txt 文件: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        raise ValueError(f"输入 txt 文件为空: {file_path}")
    return text


def get_input_txt_path() -> str:
    """优先读取命令行参数，否则使用默认 txt 路径。"""
    if len(sys.argv) > 1 and sys.argv[1].strip():
        return sys.argv[1].strip()
    return DEFAULT_INPUT_TXT_PATH


def parse_segments_json(text: str) -> List[Dict[str, str]]:
    """解析并校验模型输出的 JSON 数组。"""
    raw = extract_json_array(text)
    if raw is None:
        raise ValueError("无法从模型输出中解析出 JSON 数组")

    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("JSON 根节点必须为数组")

    parsed_segments: List[Dict[str, str]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 项不是对象")
        segment = ParsedSegment.from_dict(item)
        if segment.type == "narration":
            segment.speaker = "narrator"
        parsed_segments.append(segment.as_dict())
    return parsed_segments


def build_semantic_user_message(
    segment_type: str,
    speaker: str,
    text: str,
    previous_context: str = "",
    next_context: str = "",
) -> str:
    """组装第二层语义理解的用户消息。"""
    prev_block = previous_context.strip() or "（无）"
    next_block = next_context.strip() or "（无）"

    return f"""【条目类型】
{segment_type}

【角色】
{speaker}

【当前文本】
{text.strip()}

【前文上下文】
{prev_block}

【后文上下文】
{next_block}

请严格按 SYSTEM 要求输出单一 JSON 对象。"""


def parse_semantic_analysis_json(text: str) -> Dict[str, Any]:
    """解析并校验第二层语义理解输出。"""
    raw = extract_json_object(text)
    if raw is None:
        raise ValueError("无法从模型输出中解析出语义分析 JSON 对象")

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("语义分析 JSON 根节点必须为对象")

    try:
        result = SemanticAnalysisResult.from_dict(data)
    except KeyError as exc:
        raise ValueError(f"语义分析 JSON 缺少必要键: {exc.args[0]}") from exc
    return result.as_dict()


def build_voice_profile_user_message(
    character_id: str,
    aliases: List[str],
    sample_lines: List[str],
    narrative_hints: str = "",
) -> str:
    """组装第三层角色音色档案生成输入。"""
    alias_text = "、".join(alias for alias in aliases if alias) or "（无）"
    lines_text = "\n".join(f"- {line}" for line in sample_lines if line.strip()) or "- （无台词样本）"
    hint_text = narrative_hints.strip() or "（无）"

    return f"""【角色主名称】
{character_id}

【角色别名】
{alias_text}

【角色台词样本】
{lines_text}

【叙述补充信息】
{hint_text}

请严格按 SYSTEM 要求输出单一 JSON 对象。"""


def build_voice_type_user_message(
    character_id: str,
    aliases: List[str],
    sample_lines: List[str],
    narrative_hints: str = "",
    context_lines: Optional[List[str]] = None,
    profile: Optional[CharacterProfile] = None,
) -> str:
    """组装标签选择任务的用户消息。
    context_lines：该角色附近出现的叙述句，用于补充角色的性别 / 年龄 / 神态线索。
    profile：由画像层生成的稳定角色画像，若提供将作为主要判断依据。
    """
    alias_text = "、".join(alias for alias in aliases if alias) or "（无）"
    lines_text = "\n".join(f"- {line}" for line in sample_lines if line.strip()) or "- （无台词样本）"
    hint_text = narrative_hints.strip() or "（无）"
    context_text = "\n".join(
        f"- {line}" for line in (context_lines or []) if str(line).strip()
    ) or "- （无相邻叙述）"

    if profile is not None:
        profile_text = (
            f"- 性别: {profile.gender}\n"
            f"- 年龄段: {profile.age_band}\n"
            f"- 性格: {profile.personality or '（未描述）'}\n"
            f"- 身份/职业: {profile.occupation_or_role}\n"
            f"- 典型语气: {profile.typical_tone or '（未描述）'}\n"
            f"- 语速偏好: {profile.speech_rate_pref}\n"
            f"- 依据: {profile.evidence or '（未给出）'}"
        )
    else:
        profile_text = "- （未生成稳定画像，请仅依赖下方台词与叙述线索）"

    return f"""【角色主名称】
{character_id}

【角色别名】
{alias_text}

【角色稳定画像（来自全文视角，优先参考）】
{profile_text}

【角色台词样本】
{lines_text}

【角色相邻叙述线索（用来判断性别 / 年龄 / 性格）】
{context_text}

【叙述补充信息】
{hint_text}

选择提示：
- 优先根据"稳定画像"里的性别、年龄段、性格、身份做决定。
- 同时参考"台词样本"和"相邻叙述线索"核实画像是否合理。
- 不要只看名字，也不要只看一两句台词。

请严格按 SYSTEM 要求输出单一 JSON 对象。"""


def parse_voice_profile_json(text: str) -> Dict[str, Any]:
    """解析第三层角色音色档案草稿。"""
    raw = extract_json_object(text)
    if raw is None:
        raise ValueError("无法从模型输出中解析出角色音色档案 JSON 对象")

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("角色音色档案 JSON 根节点必须为对象")

    required_keys = ("character_id", "aliases", "voice_profile")
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"角色音色档案 JSON 缺少必要键: {missing}")

    character_id = str(data["character_id"]).strip()
    aliases = data["aliases"]
    if not character_id:
        raise ValueError("character_id 不能为空")
    if not isinstance(aliases, list):
        raise ValueError("aliases 必须为数组")

    profile = VoiceProfile.from_dict(data["voice_profile"])
    return {
        "character_id": character_id,
        "aliases": [str(alias).strip() for alias in aliases if str(alias).strip()],
        "voice_profile": profile.as_dict(),
    }


def _extract_json_object_with_fallback(*texts: str) -> Optional[str]:
    """依次尝试从多个文本中提取第一个可解析的 JSON 对象，用于应对模型将答案写入 thinking 的情况。"""
    for text in texts:
        if text:
            result = extract_json_object(text)
            if result is not None:
                return result
    return None


def _extract_json_array_with_fallback(*texts: str) -> Optional[str]:
    """依次尝试从多个文本中提取第一个可解析的 JSON 数组。"""
    for text in texts:
        if text:
            result = extract_json_array(text)
            if result is not None:
                return result
    return None


def _truncate_for_prompt(text: str, limit: int) -> str:
    """截断长文本，避免把 prompt 喂爆。"""
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.25):]
    return f"{head}\n...（省略 {len(text) - len(head) - len(tail)} 字符）...\n{tail}"


def build_character_profile_user_message(
    ocr_text: str,
    segments: List[ParsedSegment],
    candidate_ids: List[str],
    max_text_chars: int = 6000,
    max_segments: int = 200,
) -> str:
    """组装角色画像任务的用户消息：全文 + 解析好的片段 + 候选角色名。"""
    text_clip = _truncate_for_prompt(ocr_text.strip(), max_text_chars)

    segs = segments[:max_segments]
    seg_lines = []
    for idx, seg in enumerate(segs, start=1):
        seg_lines.append(
            f"[{idx}] ({seg.type}) {seg.speaker}: {seg.text.strip()}"
        )
    if len(segments) > max_segments:
        seg_lines.append(f"...（共 {len(segments)} 条，已省略其余）")
    seg_block = "\n".join(seg_lines) or "（无）"

    if candidate_ids:
        candidate_block = "\n".join(f"- {cid}" for cid in candidate_ids)
    else:
        candidate_block = "（无候选角色）"

    return f"""【原文（用来核对语境）】
{text_clip}

【已解析片段（type / speaker / 原文）】
{seg_block}

【候选角色名字（请为所有角色包括 narrator 输出画像）】
{candidate_block}

请严格按 SYSTEM 要求输出单一 JSON 数组。"""


def parse_character_profiles_json(
    text: str,
    fallback_text: str = "",
) -> List[Dict[str, Any]]:
    """解析角色画像 JSON 数组。"""
    raw = _extract_json_array_with_fallback(text, fallback_text)
    if raw is None:
        raise ValueError(
            "无法从模型输出中解析出角色画像 JSON 数组。"
            f"content 摘要: {_summarize_text_for_error(text)}；"
            f"thinking 摘要: {_summarize_text_for_error(fallback_text)}"
        )

    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("角色画像 JSON 根节点必须为数组")

    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        try:
            profile = CharacterProfile.from_dict(item)
        except Exception as exc:
            print(f"[Dialogue_Parser] 跳过第 {idx} 条画像（解析失败）: {exc}")
            continue
        # narrator 也被纳入画像列表，供 voice_binder 匹配旁白音色
        results.append(profile.as_dict())
    return results


def generate_character_profiles_raw(
    model: Any,
    tokenizer: Any,
    ocr_text: str,
    segments: List[ParsedSegment],
    candidate_ids: List[str],
    max_new_tokens: int = 4096,
    enable_thinking: bool = True,
) -> Tuple[str, str]:
    """调用模型生成角色画像，返回 (thinking, content) 原文。"""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": CHARACTER_PROFILE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_character_profile_user_message(
                ocr_text=ocr_text,
                segments=segments,
                candidate_ids=candidate_ids,
            ),
        },
    ]
    thinking_content, content = llm_chat(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    return thinking_content, content


def generate_character_profiles(
    model: Any,
    tokenizer: Any,
    ocr_text: str,
    segments: List[ParsedSegment],
    candidate_ids: List[str],
    max_new_tokens: int = 4096,
    enable_thinking: bool = True,
) -> Dict[str, CharacterProfile]:
    """生成 {character_id: CharacterProfile}。失败时返回空 dict，调用方自行降级。"""
    if not candidate_ids:
        return {}

    max_retries = 2
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            thinking_content, content = generate_character_profiles_raw(
                model=model,
                tokenizer=tokenizer,
                ocr_text=ocr_text,
                segments=segments,
                candidate_ids=candidate_ids,
                max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking,
            )
            parsed = parse_character_profiles_json(content, fallback_text=thinking_content)
        except Exception as exc:
            last_exc = exc
            print(
                f"[Dialogue_Parser] generate_character_profiles 第 {attempt}/{max_retries} 次失败：{exc}"
            )
            if attempt < max_retries:
                print("[Dialogue_Parser] 画像层即将重试...")
            continue

        profiles: Dict[str, CharacterProfile] = {}
        for item in parsed:
            try:
                profile = CharacterProfile.from_dict(item)
            except Exception as exc:
                print(f"[Dialogue_Parser] 画像项转换失败（跳过）: {exc}")
                continue
            profiles[profile.character_id] = profile

        # 对候选中 LLM 漏掉的角色，补一个最小画像，避免下游选择时拿不到 profile
        for cid in candidate_ids:
            if cid not in profiles:
                profiles[cid] = CharacterProfile(
                    character_id=cid,
                    aliases=[],
                    gender="unknown",
                    age_band="unknown",
                    personality="",
                    occupation_or_role="unknown",
                    typical_tone="",
                    speech_rate_pref="normal",
                    evidence="（画像层未覆盖，使用保守默认值）",
                )
        return profiles

    print(
        f"[Dialogue_Parser] generate_character_profiles 所有重试失败，将跳过画像层。最后错误：{last_exc}"
    )
    return {}


def parse_voice_type_selection_json(text: str, fallback_text: str = "") -> Dict[str, Any]:
    """解析角色的 voice_type 选择结果。fallback_text 可传入 thinking_content 作为备用来源。"""
    raw = _extract_json_object_with_fallback(text, fallback_text)
    if raw is None:
        raise ValueError(
            "无法从模型输出中解析出 voice_type JSON 对象。"
            f"content 摘要: {_summarize_text_for_error(text)}；"
            f"thinking 摘要: {_summarize_text_for_error(fallback_text)}"
        )

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("voice_type JSON 根节点必须为对象")

    try:
        selection = VoiceTypeSelection.from_dict(data)
    except KeyError as exc:
        raise ValueError(f"voice_type JSON 缺少必要键: {exc.args[0]}") from exc
    return selection.as_dict()


def build_voice_prompt(profile: VoiceProfile) -> str:
    """保留函数签名以兼容旧调用。Base-clone 模式下 voice_prompt 直接存 registry key。"""
    tags_text = ", ".join(profile.personality_tags)
    return (
        f"{profile.age_feel} {profile.gender}, "
        f"{profile.base_pitch} pitch, "
        f"{profile.tempo} speaking pace, "
        f"{tags_text} personality"
    )


def _collect_adjacent_narration(
    segments: List[ParsedSegment],
    index: int,
    window: int = 1,
) -> List[str]:
    """取某条 dialogue 前后的 narration 作为角色描写线索。"""
    lines: List[str] = []

    back_found = 0
    for j in range(index - 1, -1, -1):
        if back_found >= window:
            break
        if segments[j].type == "narration" and segments[j].text.strip():
            lines.insert(0, segments[j].text.strip())
            back_found += 1

    fwd_found = 0
    for j in range(index + 1, len(segments)):
        if fwd_found >= window:
            break
        if segments[j].type == "narration" and segments[j].text.strip():
            lines.append(segments[j].text.strip())
            fwd_found += 1

    return lines


def collect_character_candidates(
    segments: List[ParsedSegment],
) -> Dict[str, Dict[str, Any]]:
    """从第一层结果中汇总角色候选、样本台词与相邻叙述线索。"""
    candidates: Dict[str, Dict[str, Any]] = {}

    for index, segment in enumerate(segments):
        speaker = segment.speaker.strip()
        if segment.type != "dialogue":
            continue
        if not speaker or speaker in {"unknown", "narrator"}:
            continue

        if speaker not in candidates:
            candidates[speaker] = {
                "character_id": speaker,
                "aliases": [],
                "sample_lines": [],
                "context_lines": [],
            }

        adj = _collect_adjacent_narration(segments, index, window=1)
        for narration in adj:
            if narration not in candidates[speaker]["context_lines"]:
                candidates[speaker]["context_lines"].append(narration)

        if segment.text not in candidates[speaker]["sample_lines"]:
            candidates[speaker]["sample_lines"].append(segment.text)

    return candidates


def generate_voice_type_selection_raw(
    model: Any,
    tokenizer: Any,
    character_id: str,
    aliases: List[str],
    sample_lines: List[str],
    narrative_hints: str = "",
    context_lines: Optional[List[str]] = None,
    profile: Optional[CharacterProfile] = None,
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    allowed_keys: Optional[List[str]] = None,
    forbidden_keys: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """调用模型，仅为角色选择 voice_type 标签。支持传入允许 / 禁用的 voice_type 列表和稳定画像。"""
    system_prompt = build_voice_type_system_prompt(
        allowed_keys=allowed_keys,
        forbidden_keys=forbidden_keys,
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": build_voice_type_user_message(
                character_id=character_id,
                aliases=aliases,
                sample_lines=sample_lines,
                narrative_hints=narrative_hints,
                context_lines=context_lines,
                profile=profile,
            ),
        },
    ]

    thinking_content, content = llm_chat(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    return thinking_content, content


def generate_voice_type_selection(
    model: Any,
    tokenizer: Any,
    character_id: str,
    aliases: List[str],
    sample_lines: List[str],
    narrative_hints: str = "",
    context_lines: Optional[List[str]] = None,
    profile: Optional[CharacterProfile] = None,
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    allowed_keys: Optional[List[str]] = None,
    forbidden_keys: Optional[List[str]] = None,
) -> Tuple[VoiceTypeSelection, str, str]:
    """
    完整流程：为单个角色选择 voice_type 标签。

    allowed_keys / forbidden_keys 用来在第三层做去重，避免不同角色抢同一个 voice_type。
    context_lines 是与该角色相邻的叙述句，帮助 LLM 更精准地判断性别 / 年龄 / 性格。

    返回：(VoiceTypeSelection, thinking 文字, 原始 assistant 可见文字)
    """
    effective_allowed = allowed_keys if allowed_keys is not None else list(VOICE_DB.keys())
    forbidden_set = set(forbidden_keys or [])

    max_retries = 2
    last_exc: Exception = RuntimeError("未执行任何推理")
    for attempt in range(1, max_retries + 1):
        thinking_content, content = generate_voice_type_selection_raw(
            model=model,
            tokenizer=tokenizer,
            character_id=character_id,
            aliases=aliases,
            sample_lines=sample_lines,
            narrative_hints=narrative_hints,
            context_lines=context_lines,
            profile=profile,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            allowed_keys=effective_allowed,
            forbidden_keys=list(forbidden_set),
        )
        try:
            selection_dict = parse_voice_type_selection_json(content, fallback_text=thinking_content)
            selection = VoiceTypeSelection.from_dict(selection_dict)
            if selection.voice_type not in VOICE_DB:
                raise ValueError(f"voice_type={selection.voice_type!r} 不在 registry 中")
            if selection.voice_type in forbidden_set:
                raise ValueError(f"voice_type={selection.voice_type!r} 已被其他角色占用（forbidden）")
            return selection, thinking_content, content
        except ValueError as exc:
            last_exc = exc
            print(
                f"[Dialogue_Parser] generate_voice_type_selection 第 {attempt}/{max_retries} 次解析失败，"
                f"角色={character_id!r}，错误={exc}\n"
                f"  content   = {_summarize_text_for_error(content)}\n"
                f"  thinking  = {_summarize_text_for_error(thinking_content)}"
            )
            if attempt < max_retries:
                print("[Dialogue_Parser] 即将重试...")

    # 所有重试均失败：从仍可用的 voice_type 里挑一个
    available = [k for k in effective_allowed if k not in forbidden_set]
    if available:
        fallback_type = available[0]
    elif effective_allowed:
        fallback_type = effective_allowed[0]
    else:
        fallback_type = next(iter(VOICE_DB.keys()))

    print(
        f"[Dialogue_Parser] generate_voice_type_selection 所有重试失败，"
        f"角色={character_id!r} 使用默认 voice_type={fallback_type!r}。原始错误：{last_exc}"
    )
    fallback_selection = VoiceTypeSelection(role=character_id or "unknown", voice_type=fallback_type)
    return fallback_selection, "", ""


def create_voice_entry_from_selection(
    character_id: str,
    aliases: List[str],
    selection: VoiceTypeSelection,
) -> CharacterVoiceEntry:
    """将 voice_type 标签映射为 Base-clone 所需的 registry key（存入 voice_prompt 字段）。"""
    voice_type = selection.voice_type
    if voice_type not in SPEAKER_REGISTRY:
        fallback = "narrator" if "narrator" in SPEAKER_REGISTRY else next(iter(SPEAKER_REGISTRY.keys()))
        print(
            f"[Dialogue_Parser] voice_type={voice_type!r} 不在 speaker_registry 中，"
            f"角色={character_id!r} 回退为 {fallback!r}"
        )
        voice_type = fallback

    entry_desc = SPEAKER_REGISTRY[voice_type].get("desc", "")
    voice_profile = VoiceProfile(
        gender="unknown",
        age_feel="unknown",
        base_pitch="mid",
        tempo="normal",
        personality_tags=[voice_type, "registry"],
    )
    return CharacterVoiceEntry(
        character_id=character_id,
        aliases=aliases,
        voice_profile=voice_profile,
        voice_prompt=voice_type,
    )


def build_character_voice_library_plan_a(
    model: Any,
    tokenizer: Any,
    segments: List[ParsedSegment],
    narrative_hints_map: Optional[Dict[str, str]] = None,
    include_narrator: bool = True,
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    enforce_unique_voice_type: bool = True,
    ocr_text: str = "",
    use_character_profiles: bool = True,
    profile_max_new_tokens: int = 4096,
) -> List[CharacterVoiceEntry]:
    """
    第三层入口：从第一层结果构建角色音色库，LLM 只输出 voice_type，再映射到预定义 voice_prompt。

    - enforce_unique_voice_type=True：让每个角色（包括 narrator）选到的 voice_type 尽量不重复。
    - use_character_profiles=True：先让 LLM 通读全文，为每个候选角色生成稳定画像，
      再把画像作为主要依据传给 voice_type 选择。失败时自动降级为纯"台词+邻居"模式。
    - ocr_text：原文，用于画像层通读；为空时仅用 segments。
    """
    narrative_hints_map = narrative_hints_map or {}
    candidates = collect_character_candidates(segments)
    entries: List[CharacterVoiceEntry] = []

    # 画像层：一次 LLM 通读，为所有候选角色生成稳定画像。
    character_profiles: Dict[str, CharacterProfile] = {}
    if use_character_profiles and candidates:
        print("[Dialogue_Parser] 正在为所有候选角色生成稳定画像（通读全文）...")
        character_profiles = generate_character_profiles(
            model=model,
            tokenizer=tokenizer,
            ocr_text=ocr_text,
            segments=segments,
            candidate_ids=sorted(candidates.keys()),
            max_new_tokens=profile_max_new_tokens,
            enable_thinking=enable_thinking,
        )
        if character_profiles:
            print("[Dialogue_Parser] 角色画像结果：")
            for cid, prof in character_profiles.items():
                print(
                    f"  - {cid}: gender={prof.gender}, age={prof.age_band}, "
                    f"role={prof.occupation_or_role}, tone={prof.typical_tone}"
                )
        else:
            print("[Dialogue_Parser] 画像层失败或无结果，将仅使用台词+邻居叙述。")

    # narrator 作为正常角色加入候选中，由 voice_binder 匹配音色
    used_voice_types: set = set()

    if include_narrator:
        candidates["narrator"] = dict(
            character_id="narrator",
            aliases=[],
            sample_lines=[""],  # 旁白无台词样本
            narrative_hints="旁白叙述者，需要有清晰、稳定、中性的声音",
            gender="unknown",
            age_band="unknown",
            personality="neutral, clear, steady",
            occupation_or_role="narrator",
            typical_tone="calm and neutral",
            speech_rate_pref="normal",
            evidence="旁白叙述者，全局叙事声音",
        )

    all_keys = list(VOICE_DB.keys())

    print(f"[Dialogue_Parser] 检测到 {len(candidates)} 个候选角色: {sorted(candidates.keys())}")
    print(f"[Dialogue_Parser] registry 可用 voice_type: {all_keys}")

    for character_id in sorted(candidates.keys()):
        candidate = candidates[character_id]

        if enforce_unique_voice_type:
            available = [k for k in all_keys if k not in used_voice_types]
            forbidden = [k for k in all_keys if k in used_voice_types]
            if not available:
                # voice_type 用光了（角色数量超过 registry），只能允许重复使用。
                print(
                    f"[Dialogue_Parser] 警告：voice_type 已全部分配，角色 {character_id!r} 将不得不复用。"
                )
                available = list(all_keys)
                forbidden = []
        else:
            available = all_keys
            forbidden = []

        profile_for_char = character_profiles.get(candidate["character_id"])

        selection, _, _ = generate_voice_type_selection(
            model=model,
            tokenizer=tokenizer,
            character_id=candidate["character_id"],
            aliases=candidate["aliases"],
            sample_lines=candidate["sample_lines"],
            narrative_hints=narrative_hints_map.get(character_id, ""),
            context_lines=candidate.get("context_lines", []),
            profile=profile_for_char,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            allowed_keys=available,
            forbidden_keys=forbidden,
        )

        if enforce_unique_voice_type:
            used_voice_types.add(selection.voice_type)

        print(
            f"[Dialogue_Parser] 角色 {candidate['character_id']!r} -> voice_type={selection.voice_type!r}"
        )
        entries.append(
            create_voice_entry_from_selection(
                character_id=candidate["character_id"],
                aliases=candidate["aliases"],
                selection=selection,
            )
        )

    # 最终一致性检查：打印分配表，若仍有重复明确警告。
    assignments: Dict[str, List[str]] = {}
    for entry in entries:
        assignments.setdefault(entry.voice_prompt, []).append(entry.character_id)

    print("[Dialogue_Parser] 角色音色分配结果：")
    for voice_type, chars in assignments.items():
        marker = "  " if len(chars) <= 1 else "  !! "
        print(f"{marker}{voice_type}: {chars}")
        if len(chars) > 1 and voice_type != "narrator":
            print(f"  警告: voice_type={voice_type!r} 被多个角色共享，将导致这些角色声音相同。")

    return entries


def check_speaker_registry_files(registry: Dict[str, Dict[str, Any]] = SPEAKER_REGISTRY) -> Dict[str, bool]:
    """启动时校验每个 voice_type 的 ref_audio 是否真实存在，返回 {voice_type: exists}。"""
    status: Dict[str, bool] = {}
    missing: List[Tuple[str, str]] = []
    for key, entry in registry.items():
        ref_audio = str(entry.get("ref_audio", "")).strip()
        exists = bool(ref_audio) and os.path.isfile(ref_audio)
        status[key] = exists
        if not exists:
            missing.append((key, ref_audio))

    print("[Dialogue_Parser] 参考音频文件校验：")
    for key, ok in status.items():
        mark = "OK" if ok else "MISSING"
        print(f"  [{mark}] {key}: {registry[key].get('ref_audio', '')}")

    if missing:
        print("[Dialogue_Parser] 警告：以下 voice_type 的 ref_audio 不存在，相关片段会被跳过：")
        for key, path in missing:
            print(f"  - {key}: {path}")
    return status


def resolve_voice_prompt(
    character_id: str,
    voice_library: List[CharacterVoiceEntry],
    fallback_voice_prompt: str = "narrator",
) -> str:
    """按 character_id 或 aliases 查找固定 voice_prompt。"""
    lookup_name = character_id.strip()
    if not lookup_name:
        return fallback_voice_prompt

    for entry in voice_library:
        if lookup_name == entry.character_id:
            return entry.voice_prompt
        if lookup_name in entry.aliases:
            return entry.voice_prompt

    return fallback_voice_prompt


def get_voice_library_entry(
    character_id: str,
    voice_library: List[CharacterVoiceEntry],
) -> Optional[CharacterVoiceEntry]:
    """按角色名或别名查找音色库条目。"""
    lookup_name = character_id.strip()
    if not lookup_name:
        return None

    for entry in voice_library:
        if lookup_name == entry.character_id or lookup_name in entry.aliases:
            return entry
    return None


def build_voicedesign_instruct(
    voice_prompt: str,
    semantic_result: Optional[SemanticAnalysisResult] = None,
) -> str:
    """将固定 voice_prompt 与情感提示组合为 VoiceDesign instruct。

    设计原则：
    - voice_prompt 是唯一的音色锚点，必须逐字固定、放在最前、不被改写。
      VoiceDesign 模型对 instruct 前半段极为敏感，任何措辞变动都会导致音色漂移。
    - 情感修饰只追加在 voice_prompt 之后，且措辞尽量简短，避免覆盖音色锚点的权重。
    - 无语义结果时只输出 voice_prompt 本身，让模型用默认发音风格朗读。
    """
    if semantic_result is None:
        return voice_prompt

    intensity = max(0.0, min(1.0, float(semantic_result.emotion_intensity)))
    if intensity < 0.34:
        intensity_word = "slightly"
    elif intensity < 0.67:
        intensity_word = "moderately"
    else:
        intensity_word = "noticeably"

    rate_map = {"slow": "slowly", "normal": "at a natural pace", "fast": "quickly"}
    rate_word = rate_map.get(semantic_result.speech_rate, "at a natural pace")

    # 情感修饰极度精简：只保留情绪强度+情绪+语速三项，避免长句稀释音色锚点的影响力。
    return (
        f"{voice_prompt}, "
        f"speaking {rate_word}, "
        f"{intensity_word} {semantic_result.emotion}"
    )


def load_tts_clone_model(
    model_dir: str = TTS_CLONE_MODEL_DIR,
    device: str = "cuda",
    dtype=None,
    attn_implementation: str = "sdpa",
    max_seq_len: int = 2048,
):
    if dtype is None:
        dtype = torch.bfloat16 if torch is not None else None
    """加载 Qwen3-TTS Base 克隆模型。"""
    if FasterQwen3TTS is None:
        raise ImportError(
            "未能导入 faster_qwen3_tts.FasterQwen3TTS，请确认已安装 Qwen3-TTS 相关依赖。"
        )

    return FasterQwen3TTS.from_pretrained(
        model_dir,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        max_seq_len=max_seq_len,
    )


# 兼容旧代码路径：保留同名别名，避免外部调用断掉。
load_voicedesign_tts_model = load_tts_clone_model


def resolve_registry_entry(voice_type: str) -> Dict[str, Any]:
    """按 voice_type（registry key）获取完整条目；缺失时 fallback 到 narrator。"""
    if voice_type in SPEAKER_REGISTRY:
        return SPEAKER_REGISTRY[voice_type]
    if "narrator" in SPEAKER_REGISTRY:
        return SPEAKER_REGISTRY["narrator"]
    return next(iter(SPEAKER_REGISTRY.values()))


def synthesize_in_memory(
    tts_model: Any,
    text: str,
    ref_audio: str,
    ref_text: str,
    language: str = TTS_CLONE_LANGUAGE,
    chunk_size: int = TTS_CLONE_CHUNK_SIZE,
    warmup: bool = False,
) -> Tuple[np.ndarray, int]:
    """使用 Qwen3-TTS Base 克隆合成单条语音，返回 (audio, sample_rate)，不落盘。"""
    if warmup:
        warmup_gen = tts_model.generate_voice_clone_streaming(
            text="预热",
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text,
            chunk_size=chunk_size,
        )
        next(warmup_gen)

    gen = tts_model.generate_voice_clone_streaming(
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
        chunk_size=chunk_size,
    )
    first_chunk, sr, _timing = next(gen)
    chunks = [first_chunk]
    for audio_chunk, _, _ in gen:
        chunks.append(audio_chunk)
    full_audio = np.concatenate(chunks)
    return full_audio, sr


def make_silence(duration_ms: int, sample_rate: int, channels: int = 1) -> np.ndarray:
    """生成指定毫秒数的静音段，与目标音频形状对齐。"""
    samples = int(sample_rate * max(0, duration_ms) / 1000)
    if samples <= 0:
        return np.zeros((0,), dtype=np.float32) if channels == 1 else np.zeros((0, channels), dtype=np.float32)
    if channels == 1:
        return np.zeros((samples,), dtype=np.float32)
    return np.zeros((samples, channels), dtype=np.float32)


def decide_pause_ms(prev_segment: Optional[ParsedSegment], current_segment: ParsedSegment,
                    *, prev_emotion: str = "neutral", prev_intensity: float = 0.3,
                    rng: Optional[Any] = None) -> int:
    if prev_segment is None:
        return 0
    if current_segment.type == "narration" and prev_segment.type == "narration":
        base = 700
    elif current_segment.type == "narration" or prev_segment.type == "narration":
        base = 400
    elif prev_segment.speaker != current_segment.speaker:
        base = 280
    else:
        base = 150

    if prev_emotion in ("sad", "fearful") and prev_intensity > 0.6:
        base = int(base * 1.4)
    elif prev_emotion in ("angry", "surprised") and prev_intensity > 0.6 \
            and current_segment.type == "dialogue":
        base = int(base * 0.7)

    if rng is not None:
        base = int(base * rng.uniform(0.85, 1.15))

    return base


def _sanitize_filename_component(text: str, limit: int = 40) -> str:
    """将文本裁剪并清洗为适合文件名的片段。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text.strip(), flags=re.UNICODE)
    cleaned = cleaned.strip("_")
    if not cleaned:
        cleaned = "segment"
    return cleaned[:limit]


def generate_hybrid_voice_identity(
    model: Any,
    tokenizer: Any,
    character_id: str,
    line: str,
    voice_library: List[CharacterVoiceEntry],
    segment_type: str = "dialogue",
    previous_context: str = "",
    next_context: str = "",
    semantic_result: Optional[SemanticAnalysisResult] = None,
    fallback_voice_type: str = "narrator",
    max_semantic_new_tokens: int = 1024,
    enable_thinking: bool = True,
) -> Tuple[HybridVoiceIdentity, SemanticAnalysisResult, str, str]:
    """
    融合第三层标签映射结果与语义理解，输出可直接供 TTS 使用的身份结果。

    返回：(HybridVoiceIdentity, SemanticAnalysisResult, selection_thinking, selection_content)
    """
    voice_entry = get_voice_library_entry(character_id, voice_library)
    if voice_entry is None:
        fallback_voice_type = fallback_voice_type if fallback_voice_type in VOICE_DB else "narrator"
        fallback_selection = VoiceTypeSelection(role=character_id.strip() or "narrator", voice_type=fallback_voice_type)
        voice_entry = create_voice_entry_from_selection(
            character_id=character_id.strip() or "narrator",
            aliases=[],
            selection=fallback_selection,
        )

    if semantic_result is None:
        semantic_result, _, _ = generate_semantic_analysis(
            model=model,
            tokenizer=tokenizer,
            segment_type=segment_type,
            speaker=character_id,
            text=line,
            previous_context=previous_context,
            next_context=next_context,
            max_new_tokens=max_semantic_new_tokens,
            enable_thinking=enable_thinking,
        )

    hybrid = HybridVoiceIdentity(
        role=character_id,
        voice_type=next(
            (voice_type for voice_type, prompt in VOICE_DB.items() if prompt == voice_entry.voice_prompt),
            fallback_voice_type,
        ),
        voice_prompt=voice_entry.voice_prompt,
        instruct=build_voicedesign_instruct(voice_entry.voice_prompt, semantic_result),
    )
    return hybrid, semantic_result, "", hybrid.instruct


def generate_dialogue_parse_raw(
    model: Any,
    tokenizer: Any,
    ocr_text: str,
    previous_context: str = "",
    max_new_tokens: int = 4096,
    enable_thinking: bool = True,
) -> Tuple[str, str]:
    """调用模型，返回 thinking 与最终可见输出。"""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_message(
                ocr_text=ocr_text,
                previous_context=previous_context,
            ),
        },
    ]

    thinking_content, content = llm_chat(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    return thinking_content, content


def generate_dialogue_parse(
    model: Any,
    tokenizer: Any,
    ocr_text: str,
    previous_context: str = "",
    max_new_tokens: int = 4096,
    enable_thinking: bool = True,
) -> Tuple[List[ParsedSegment], str, str]:
    """
    完整流程：生成并解析结构化片段。

    返回：(ParsedSegment 列表, thinking 文字, 原始 assistant 可见文字)
    """
    thinking_content, content = generate_dialogue_parse_raw(
        model=model,
        tokenizer=tokenizer,
        ocr_text=ocr_text,
        previous_context=previous_context,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )

    try:
        segment_dicts = parse_segments_json(content)
    except Exception as exc:
        raise ValueError(
            "解析对话分段失败。"
            f"ocr_text 摘要: {_summarize_text_for_error(ocr_text)}；"
            f"模型输出摘要: {_summarize_text_for_error(content)}"
        ) from exc
    segments = [ParsedSegment.from_dict(item) for item in segment_dicts]
    return segments, thinking_content, content


def generate_semantic_analysis_raw(
    model: Any,
    tokenizer: Any,
    segment_type: str,
    speaker: str,
    text: str,
    previous_context: str = "",
    next_context: str = "",
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
) -> Tuple[str, str]:
    """调用模型，返回单条语义理解的 thinking 与最终输出。"""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SEMANTIC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_semantic_user_message(
                segment_type=segment_type,
                speaker=speaker,
                text=text,
                previous_context=previous_context,
                next_context=next_context,
            ),
        },
    ]

    thinking_content, content = llm_chat(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    return thinking_content, content


def generate_semantic_analysis(
    model: Any,
    tokenizer: Any,
    segment_type: str,
    speaker: str,
    text: str,
    previous_context: str = "",
    next_context: str = "",
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
) -> Tuple[SemanticAnalysisResult, str, str]:
    """
    完整流程：对单条 dialogue / narration 做语义理解。

    返回：(SemanticAnalysisResult, thinking 文字, 原始 assistant 可见文字)
    """
    thinking_content, content = generate_semantic_analysis_raw(
        model=model,
        tokenizer=tokenizer,
        segment_type=segment_type,
        speaker=speaker,
        text=text,
        previous_context=previous_context,
        next_context=next_context,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    result_dict = parse_semantic_analysis_json(content)
    result = SemanticAnalysisResult.from_dict(result_dict)
    return result, thinking_content, content


def demo() -> None:
    """从 txt 文件读取文本，遍历所有片段执行解析、标签映射与 VoiceDesign 合成。"""
    # 启动时先校验 speaker_registry 里的 ref_audio 是否都存在，便于尽早发现路径/扩展名问题。
    check_speaker_registry_files()

    model, tokenizer = load_model_and_tokenizer(MODEL_LOAD_PATH)
    input_txt_path = get_input_txt_path()
    ocr_text = load_text_from_file(input_txt_path)

    print(f"input_txt_path={input_txt_path}")

    segments, thinking_content, content = generate_dialogue_parse(
        model,
        tokenizer,
        ocr_text=ocr_text,
        previous_context="（无）",
        max_new_tokens=4096,
        enable_thinking=True,
    )

    print("thinking content:", thinking_content)
    print("content:", content)
    print(
        "parsed segments:",
        json.dumps([segment.as_dict() for segment in segments], ensure_ascii=False, indent=2),
    )

    voice_library = build_character_voice_library_plan_a(
        model,
        tokenizer,
        segments,
        narrative_hints_map={},
        include_narrator=True,
        max_new_tokens=1024,
        enable_thinking=True,
        ocr_text=ocr_text,
        use_character_profiles=True,
        profile_max_new_tokens=4096,
    )

    print(
        "voice library:",
        json.dumps([entry.as_dict() for entry in voice_library], ensure_ascii=False, indent=2),
    )
    print("narrator voice_prompt:", resolve_voice_prompt("narrator", voice_library))

    tts_model = load_tts_clone_model()

    # 为每个角色构建固定的 (ref_audio, ref_text) 参考样本并缓存。
    # 关键设计：同一角色的所有片段必须使用完全相同的参考样本，
    # Qwen3-TTS Base 会在物理层面锁死角色音色，不随片段情绪发生音色漂移。
    def _ref_for_voice_type(voice_type: str) -> Tuple[str, str]:
        entry_raw = resolve_registry_entry(voice_type)
        return str(entry_raw.get("ref_audio", "")), str(entry_raw.get("transcript", ""))

    narrator_ref = _ref_for_voice_type("narrator")
    character_ref_cache: Dict[str, Tuple[str, str]] = {
        "narrator": narrator_ref,
        "unknown":  narrator_ref,
        "":         narrator_ref,
    }
    for entry in voice_library:
        character_ref_cache[entry.character_id] = _ref_for_voice_type(entry.voice_prompt)
        for alias in entry.aliases:
            character_ref_cache.setdefault(alias, _ref_for_voice_type(entry.voice_prompt))

    combined_chunks: List[np.ndarray] = []
    final_sr: Optional[int] = None
    final_channels = 1
    rendered_segment_count = 0
    skipped_segments: List[Dict[str, Any]] = []
    warmed_up = False
    prev_segment: Optional[ParsedSegment] = None

    for index, segment in enumerate(segments, start=1):
        if not segment.text or not segment.text.strip():
            skipped_segments.append({"index": index, "reason": "empty_text", "segment": segment.as_dict()})
            continue

        speaker_key = segment.speaker if segment.type == "dialogue" else "narrator"
        ref_pair = character_ref_cache.get(speaker_key)
        if ref_pair is None:
            voice_type = resolve_voice_prompt(speaker_key, voice_library)
            ref_pair = _ref_for_voice_type(voice_type)
            character_ref_cache[speaker_key] = ref_pair

        ref_audio, ref_text = ref_pair

        try:
            audio, sr = synthesize_in_memory(
                tts_model=tts_model,
                text=segment.text,
                ref_audio=ref_audio,
                ref_text=ref_text,
                language=TTS_CLONE_LANGUAGE,
                chunk_size=TTS_CLONE_CHUNK_SIZE,
                warmup=not warmed_up,
            )
        except Exception as exc:
            print(f"[warn] 片段 {index} 合成失败，已跳过: {exc}")
            skipped_segments.append(
                {
                    "index": index,
                    "reason": "tts_failed",
                    "error": str(exc),
                    "segment": segment.as_dict(),
                }
            )
            continue

        warmed_up = True

        if final_sr is None:
            final_sr = sr
            final_channels = 1 if audio.ndim == 1 else audio.shape[1]
        elif sr != final_sr:
            print(
                f"[warn] 片段 {index} 采样率不一致 (当前 {sr}, 预期 {final_sr})，已跳过。"
            )
            skipped_segments.append(
                {
                    "index": index,
                    "reason": "sample_rate_mismatch",
                    "current_sr": sr,
                    "expected_sr": final_sr,
                    "segment": segment.as_dict(),
                }
            )
            continue

        pause_ms = decide_pause_ms(prev_segment, segment)
        if pause_ms > 0:
            silence = make_silence(pause_ms, final_sr, channels=final_channels)
            if silence.size > 0:
                combined_chunks.append(silence)

        combined_chunks.append(audio)
        rendered_segment_count += 1
        prev_segment = segment

    if not combined_chunks or final_sr is None:
        raise RuntimeError("没有任何片段被合成，无法导出整体音频。")

    full_audio = np.concatenate(combined_chunks)
    output_path = "dialogue_parser_combined_full_audio.wav"
    sf.write(output_path, full_audio, final_sr)

    audio_duration_s = len(full_audio) / final_sr if final_sr else 0.0
    print(
        "combined synthesis result:",
        json.dumps(
            {
                "combined_audio_path": output_path,
                "sample_rate": final_sr,
                "total_samples": int(len(full_audio)),
                "audio_duration_s": audio_duration_s,
                "rendered_segment_count": rendered_segment_count,
                "skipped_segment_count": len(skipped_segments),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )

    if skipped_segments:
        print("skipped segments:", json.dumps(skipped_segments, ensure_ascii=False, indent=2))


def demo_cosyvoice() -> None:
    """CosyVoice 2 情感 TTS 管线：语义分析 → 情感 instruct → 克隆 + 情感合成。

    与 demo() 的区别：
    - demo() 用 Qwen3-TTS Base 纯克隆，无情感控制
    - demo_cosyvoice() 用 CosyVoice 2 的 inference_instruct2：
      ref_audio 锁定音色 + instruct 控制情绪/语速
    """
    from cosyvoice_tts import (
        load_cosyvoice_model,
        build_cosyvoice_instruct,
        synthesize_with_prosody,
    )

    # 1. 加载 LLM（DeepSeek API）+ CosyVoice 2
    model, tokenizer = load_model_and_tokenizer()
    cosyvoice = load_cosyvoice_model()

    # 2. 解析文本
    input_txt_path = get_input_txt_path()
    ocr_text = load_text_from_file(input_txt_path)
    print(f"input_txt_path={input_txt_path}")

    segments, thinking_content, content = generate_dialogue_parse(
        model, tokenizer,
        ocr_text=ocr_text,
        previous_context="（无）",
        max_new_tokens=4096,
        enable_thinking=True,
    )
    print(f"解析到 {len(segments)} 个片段")

    # 3. 构建角色音色库
    voice_library = build_character_voice_library_plan_a(
        model, tokenizer, segments,
        narrative_hints_map={},
        include_narrator=True,
        max_new_tokens=1024,
        enable_thinking=True,
        ocr_text=ocr_text,
        use_character_profiles=True,
        profile_max_new_tokens=4096,
    )

    # 4. 为每个角色构建 ref_audio 缓存
    def _ref_for_voice_type(voice_type: str) -> str:
        entry_raw = resolve_registry_entry(voice_type)
        return str(entry_raw.get("ref_audio", ""))

    narrator_ref = _ref_for_voice_type("narrator")
    character_ref_cache: Dict[str, str] = {
        "narrator": narrator_ref,
        "unknown":  narrator_ref,
        "":         narrator_ref,
    }
    for entry in voice_library:
        character_ref_cache[entry.character_id] = _ref_for_voice_type(entry.voice_prompt)
        for alias in entry.aliases:
            character_ref_cache.setdefault(alias, _ref_for_voice_type(entry.voice_prompt))

    # 5. 逐句语义分析 + 情感合成
    combined_chunks: List[np.ndarray] = []
    final_sr: Optional[int] = None
    rendered_count = 0
    skipped: List[Dict[str, Any]] = []
    prev_segment: Optional[ParsedSegment] = None

    for index, segment in enumerate(segments, start=1):
        if not segment.text or not segment.text.strip():
            skipped.append({"index": index, "reason": "empty_text"})
            continue

        # 5a. 语义分析：LLM 判断这句话的情绪、强度、语速
        speaker_key = segment.speaker if segment.type == "dialogue" else "narrator"
        prev_ctx = prev_segment.text[:80] if prev_segment else "（无）"
        next_ctx = ""
        if index < len(segments):
            next_ctx = segments[index].text[:80] if segments[index].text else ""

        try:
            semantic, sem_think, sem_content = generate_semantic_analysis(
                model, tokenizer,
                segment_type=segment.type,
                speaker=speaker_key,
                text=segment.text,
                previous_context=prev_ctx,
                next_context=next_ctx,
                max_new_tokens=512,
                enable_thinking=True,
            )
            emotion = semantic.emotion
            intensity = semantic.emotion_intensity
            speech_rate = semantic.speech_rate
        except Exception as exc:
            print(f"[warn] 片段 {index} 语义分析失败: {exc}，使用默认中性情感")
            emotion = "neutral"
            intensity = 0.3
            speech_rate = "normal"

        # 5b. 构建 CosyVoice instruct（不含语速——由 emotion + prosody 标记自然控制）
        instruct = build_cosyvoice_instruct(
            emotion=emotion,
            intensity=intensity,
        )

        # 5c. 获取参考音频
        ref_audio = character_ref_cache.get(speaker_key)
        if ref_audio is None:
            voice_type = resolve_voice_prompt(speaker_key, voice_library)
            ref_audio = _ref_for_voice_type(voice_type)
            character_ref_cache[speaker_key] = ref_audio

        if not ref_audio or not os.path.isfile(ref_audio):
            skipped.append({"index": index, "reason": f"missing ref_audio: {ref_audio}"})
            continue

        # 5d. CosyVoice 情感合成（带韵律注入）
        try:
            audio, sr, prosody_applied = synthesize_with_prosody(
                model=cosyvoice,
                text=segment.text,
                ref_audio=ref_audio,
                instruct=instruct,
                semantic=semantic,
            )
        except Exception as exc:
            print(f"[warn] 片段 {index} CosyVoice 合成失败: {exc}")
            skipped.append({"index": index, "reason": "cosyvoice_failed", "error": str(exc)})
            continue

        if final_sr is None:
            final_sr = sr
        elif sr != final_sr:
            skipped.append({"index": index, "reason": "sr_mismatch"})
            continue

        # 5e. 插入停顿
        pause_ms = decide_pause_ms(prev_segment, segment)
        if pause_ms > 0 and final_sr:
            silence = make_silence(pause_ms, final_sr)
            if silence.size > 0:
                combined_chunks.append(silence)

        combined_chunks.append(audio)
        rendered_count += 1
        prev_segment = segment

        if index % 5 == 0:
            prosody_info = f", prosody={prosody_applied}" if prosody_applied else ""
            print(f"  进度: {index}/{len(segments)} (emotion={emotion}, intensity={intensity:.1f}, rate={speech_rate}{prosody_info})")

    # 6. 导出
    if not combined_chunks:
        raise RuntimeError("没有片段被合成，无法导出。")

    full_audio = np.concatenate(combined_chunks)
    output_path = "cosyvoice_combined_full_audio.wav"
    sf.write(output_path, full_audio, final_sr)

    duration = len(full_audio) / final_sr
    print(f"\n✓ CosyVoice 情感合成完成:")
    print(f"  output: {output_path}")
    print(f"  duration: {duration:.1f}s")
    print(f"  rendered: {rendered_count}/{len(segments)}")
    if skipped:
        print(f"  skipped: {len(skipped)}")


if __name__ == "__main__":
    # demo()           # 旧版：Qwen3-TTS 纯克隆
    demo_cosyvoice()   # 新版：CosyVoice 2 情感 TTS