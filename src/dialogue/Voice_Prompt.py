"""OpenAI-compatible chat and voice direction for IterDrama.

The desktop passes its selected client and model. The CLI uses the writer
profile, or an explicitly configured legacy DeepSeek profile.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


def default_voice_model():
    from audio_drama.model_router import director_settings
    return director_settings()[2]


def __getattr__(name):
    # Older experiment loggers read this name. Resolve it only on demand.
    if name == "DS_MODEL":
        return default_voice_model()
    raise AttributeError(name)


# ============================================================
# 提示词（保持不变）
# ============================================================

SYSTEM_PROMPT = """你是一位专业的配音导演与声音设计师。
任务：在给定「角色设定」与「当前这句台词的情境」时，推断该角色说这句话时应采用的声音风格参数。

输出要求（必须严格遵守）：
1. 只输出一个 JSON 对象，不要输出多余说明、Markdown 围栏或注解。
2. JSON 键必须且只能包含以下 6 个字段（键名完全一致）：
   - pitch：整数，表示音高偏移（半音），例如 -2 表示略低沉；0 为中性。
   - speed：浮点数，语速倍率，建议范围约 0.75～1.25，1.0 为正常。
   - emotion：字符串，情绪标签（如 neutral / sad / angry / happy / suppressed_sadness 等）。
   - breathiness：浮点数，气声程度 0.0～1.0，越大越「带气声」。
   - pause_before_ms：整数，句首停顿毫秒数，0 表示不停。
   - pause_after_ms：整数，句尾停顿毫秒数。

3. 数值须合理、可落地到常见 TTS 或后处理管线；若信息不足，用保守中性值并在情绪上贴近角色。"""


@dataclass
class VoiceStyleParams:
    """从模型输出解析后的语音风格参数。"""

    pitch: int
    speed: float
    emotion: str
    breathiness: float
    pause_before_ms: int
    pause_after_ms: int

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VoiceStyleParams":
        return cls(
            pitch=int(d["pitch"]),
            speed=float(d["speed"]),
            emotion=str(d["emotion"]),
            breathiness=float(d["breathiness"]),
            pause_before_ms=int(d["pause_before_ms"]),
            pause_after_ms=int(d["pause_after_ms"]),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pitch": self.pitch,
            "speed": self.speed,
            "emotion": self.emotion,
            "breathiness": self.breathiness,
            "pause_before_ms": self.pause_before_ms,
            "pause_after_ms": self.pause_after_ms,
        }


def build_user_message(
    character_profile: str,
    line: str,
    line_emotion: str,
    scene_context: str,
) -> str:
    """组装用户消息：角色设定 + 当前句与情绪 + 剧情脉络。"""
    return f"""【角色设定】
{character_profile.strip()}

【当前这句台词】
{line.strip()}

【这句话当下的情绪与演绎重点】
{line_emotion.strip()}

【剧情／场景脉络】
{scene_context.strip()}

请依「配音导演」视角，输出符合 SYSTEM 要求的单一 JSON 对象。"""


# ============================================================
# DeepSeek API LLM 后端
# ============================================================


def load_model_and_tokenizer(
    model_dir: Optional[str] = None,
    torch_dtype: str = "auto",
    device_map: str = "auto",
    *,
    local_files_only: bool = True,
    trust_remote_code: bool = True,
) -> Tuple[OpenAI, None]:
    """Load the configured director lazily, without consulting other apps' credentials."""
    from audio_drama.model_router import client_options, director_settings

    key, url, _ = director_settings()
    if not key:
        raise RuntimeError("请先配置写作模型 WRITER_API_KEY，或使用中性配音 --neutral")
    return OpenAI(api_key=key, base_url=url, max_retries=0, **client_options(url)), None


class LLMOutputError(ValueError):
    """Completion failed; never substitute reasoning for a final answer."""
    def __init__(self, reason, usage=None):
        self.finish_reason = reason
        self.usage = usage
        super().__init__(f"LLM output incomplete/empty: {reason}")


def llm_chat(
    model: OpenAI,
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    temperature: float = 0.7,
    model_name: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    json_mode: bool = False,
) -> Tuple[str, str]:
    """统一 LLM 调用入口：messages -> (thinking, content)。

    优先使用显式指定的模型，其余情况沿用写作配置。
    enable_thinking=True 时使用 deepseek 的 reasoning 模式。
    reasoning_effort 传入 OpenAI 兼容的思考强度（low/medium/high），None 则不传。
    """
    # 将 messages 转为 OpenAI 格式（已兼容）
    request_timeout = float(os.environ.get("LLM_REQUEST_TIMEOUT_S", "360"))
    create_kwargs = {
        "model": model_name or default_voice_model(),
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "timeout": request_timeout,
    }
    from urllib.parse import urlparse
    host = urlparse(str(getattr(model, "base_url", ""))).hostname or ""
    is_deepseek = host == "api.deepseek.com" or str(create_kwargs["model"]).lower().startswith("deepseek")
    if is_deepseek:
        create_kwargs["extra_body"] = {"thinking": {"type": "enabled" if enable_thinking else "disabled"}}
    # 未知代理默认不发送可选参数，可显式声明支持 JSON 模式。
    if json_mode and (is_deepseek or host == "api.openai.com" or os.getenv("LLM_JSON_MODE") == "1"):
        create_kwargs["response_format"] = {"type": "json_object"}
    if reasoning_effort:
        create_kwargs["reasoning_effort"] = reasoning_effort
    response = model.chat.completions.create(**create_kwargs)

    if not response.choices:
        raise LLMOutputError("no_choices", getattr(response, "usage", None))
    choice = response.choices[0]
    finish = getattr(choice, "finish_reason", None)
    if finish != "stop":
        raise LLMOutputError(finish or "unknown", getattr(response, "usage", None))
    message = choice.message

    # DeepSeek 的 reasoning_content 在 message 级别（通过兼容字段）
    thinking = ""
    content = message.content or ""

    # 尝试提取 reasoning_content
    if hasattr(message, "reasoning_content") and message.reasoning_content:
        thinking = message.reasoning_content

    # 也尝试从 model_extra 中获取
    if not thinking and hasattr(message, "model_extra"):
        extra = message.model_extra or {}
        thinking = extra.get("reasoning_content", "")

    if not content.strip():
        raise LLMOutputError("empty_content", getattr(response, "usage", None))
    if json_mode:
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise LLMOutputError("expected_json_object", getattr(response, "usage", None))

    return thinking, content


def split_thinking_and_answer(
    output_ids,
    tokenizer,
    thinking_end_token_id: Optional[int] = None,
) -> Tuple[str, str]:
    """兼容旧接口：API 模式下 output_ids 应为 (thinking, content) 元组。
    
    或如果是字符串，直接解析为 (thinking, content)。
    """
    if isinstance(output_ids, (tuple, list)) and len(output_ids) == 2:
        return str(output_ids[0] or ""), str(output_ids[1] or "")
    # 兜底
    text = str(output_ids) if output_ids else ""
    return "", text


# ============================================================
# JSON 工具与示意流程（保留旧 API）
# ============================================================

_JSON_OBJECT_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def extract_json_object(text: str) -> Optional[str]:
    """从模型文字中尽量抽出第一个 JSON 对象字符串。"""
    if not text:
        return None
    t = text.strip()
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", t, re.IGNORECASE)
    if fence:
        t = fence.group(1).strip()

    try:
        json.loads(t)
        return t
    except json.JSONDecodeError:
        pass

    for m in _JSON_OBJECT_RE.finditer(t):
        chunk = m.group(0)
        try:
            json.loads(chunk)
            return chunk
        except json.JSONDecodeError:
            continue
    return None


REQUIRED_KEYS = (
    "pitch",
    "speed",
    "emotion",
    "breathiness",
    "pause_before_ms",
    "pause_after_ms",
)


def parse_voice_params_json(text: str) -> Dict[str, Any]:
    """将模型输出解析为字典；缺键或类型不符时抛出 ValueError。"""
    raw = extract_json_object(text)
    if raw is None:
        raise ValueError("无法从模型输出中解析出 JSON 对象")

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须为对象")

    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"JSON 缺少必要键: {missing}")

    return {
        "pitch": int(data["pitch"]),
        "speed": float(data["speed"]),
        "emotion": str(data["emotion"]),
        "breathiness": float(data["breathiness"]),
        "pause_before_ms": int(data["pause_before_ms"]),
        "pause_after_ms": int(data["pause_after_ms"]),
    }


def generate_voice_style_raw(
    model: OpenAI,
    tokenizer: Any,
    character_profile: str,
    line: str,
    line_emotion: str,
    scene_context: str,
    max_new_tokens: int = 2048,
    enable_thinking: bool = True,
) -> Tuple[str, str]:
    """调用模型，返回 (thinking_content, assistant_visible_content)。"""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_message(
                character_profile=character_profile,
                line=line,
                line_emotion=line_emotion,
                scene_context=scene_context,
            ),
        },
    ]
    return llm_chat(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )


def generate_voice_style_params(
    model: OpenAI,
    tokenizer: Any,
    character_profile: str,
    line: str,
    line_emotion: str,
    scene_context: str,
    max_new_tokens: int = 2048,
    enable_thinking: bool = True,
) -> Tuple[VoiceStyleParams, str, str]:
    """完整流程：生成并解析为 VoiceStyleParams。

    返回：(参数对象, thinking 文字, 原始 assistant 可见文字)
    """
    thinking_content, content = generate_voice_style_raw(
        model=model,
        tokenizer=tokenizer,
        character_profile=character_profile,
        line=line,
        line_emotion=line_emotion,
        scene_context=scene_context,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    params_dict = parse_voice_params_json(content)
    return VoiceStyleParams.from_dict(params_dict), thinking_content, content


def demo() -> None:
    """与示意文件相近的范例：李明、「你走吧」、压抑悲伤。"""
    client, tokenizer = load_model_and_tokenizer()

    character_profile = """姓名：李明
性别／年龄：男，35 岁
性格：外表冷静，内心情绪压抑，说话简短克制。"""

    line = "你走吧。"
    line_emotion = "强烈压抑的悲伤，语气克制但尾音略颤。"
    scene_context = "刚得知女友即将离开，两人沉默对峙后他选择先开口结束场面。"

    params, thinking_content, content = generate_voice_style_params(
        client,
        tokenizer,
        character_profile=character_profile,
        line=line,
        line_emotion=line_emotion,
        scene_context=scene_context,
        max_new_tokens=2048,
        enable_thinking=True,
    )

    print("thinking content:", thinking_content)
    print("content:", content)
    print("parsed params:", json.dumps(params.as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo()
