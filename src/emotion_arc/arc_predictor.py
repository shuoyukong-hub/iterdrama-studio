from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from audio_drama.config import Config
Config.ensure_import_paths()
from dialogue.Voice_Prompt import llm_chat, load_model_and_tokenizer, extract_json_object

ARC_WAYPOINT_COUNT = 12
VALID_EMOTIONS = {"neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted"}


@dataclass
class ArcPoint:
    position_pct: float
    emotion: str
    intensity: float
    speech_rate: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "position_pct": self.position_pct,
            "emotion": self.emotion,
            "intensity": self.intensity,
            "speech_rate": self.speech_rate,
        }


@dataclass
class EmotionArc:
    story_title: str
    arc_points: List[ArcPoint]
    summary: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmotionArc":
        points = []
        for p in data["arc"]:
            raw_emotion = str(p["emotion"]).strip().lower()
            if raw_emotion not in VALID_EMOTIONS:
                raw_emotion = "neutral"
            points.append(ArcPoint(
                position_pct=float(p["position_pct"] if "position_pct" in p else p["position"]),
                emotion=raw_emotion,
                intensity=float(p["intensity"]),
                speech_rate=str(p.get("speech_rate", "normal")).strip() if str(p.get("speech_rate", "normal")).strip() in {"slow", "normal", "fast"} else "normal",
            ))
        if not points:
            raise ValueError("情绪弧线不能为空")
        for p in points:
            if not math.isfinite(p.position_pct) or not 0 <= p.position_pct <= 1:
                raise ValueError("弧线位置必须为 0~1 有限数值")
            if not math.isfinite(p.intensity) or not 0 <= p.intensity <= 1:
                raise ValueError("情绪强度必须为 0~1 有限数值")
        points.sort(key=lambda p: p.position_pct)
        if len({p.position_pct for p in points}) != len(points):
            raise ValueError("弧线位置不能重复")
        return cls(
            story_title=str(data.get("title", "")),
            arc_points=points,
            summary=str(data.get("summary", "")),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "title": self.story_title,
            "arc": [p.as_dict() for p in self.arc_points],
            "summary": self.summary,
        }


_ARC_SYSTEM_PROMPT = f"""你是一位故事情绪分析师。你的任务是读取一个完整故事，画出故事的情绪弧线。

输出要求（必须严格遵守）：
1. 只输出一个 JSON 对象，不要输出任何解释、Markdown 围栏、注释。
2. JSON 必须包含三个顶层键：title, arc, summary。
3. title：故事标题（字符串）。
4. summary：一句话描述情绪弧线的走向（如"从平静到开心再到震惊最后释然"）。
5. arc：精确 {ARC_WAYPOINT_COUNT} 个采样点组成的数组，按故事时间顺序排列。
   每个采样点包含：
   - position：0.0 到 1.0 之间的浮点数，表示在故事中的位置（开头=0，结尾=1）
   - emotion：情绪标签，必须从以下选择：{', '.join(sorted(VALID_EMOTIONS))}
   - intensity：0.0 到 1.0 之间的浮点数，表示情绪强度
   - speech_rate：语速，必须从 slow / normal / fast 中选择

6. arc 数组的第一个点 position 必须为 0.0，最后一个点 position 必须为 1.0。
7. 采样点之间 position 应均匀分布（间隔约 {1.0/(ARC_WAYPOINT_COUNT-1):.2f}）。
8. 情绪变化应有合理轨迹：相邻采样点的 emotion 通常不会剧烈跳跃（除非剧情突变）。

只输出 JSON，不要任何其它内容。"""


def build_arc_user_message(story_text: str) -> str:
    max_chars = 8000
    text = story_text  # 不静默丢弃故事后半段
    return f"""【完整故事文本】

{text}

请按 SYSTEM 要求输出情绪弧线 JSON。"""


_prompt_cleaner = re.compile(r"```(?:json)?\s*|\s*```", re.IGNORECASE)


def predict_emotion_arc(story_text: str, title: str = "", *, client=None, model_name=None) -> EmotionArc:
    model, tokenizer = (client, None) if client is not None else load_model_and_tokenizer()
    messages = [
        {"role": "system", "content": _ARC_SYSTEM_PROMPT},
        {"role": "user", "content": build_arc_user_message(story_text)},
    ]

    thinking, content = llm_chat(
        model=model,
        **({"model_name": model_name} if model_name else {}),
        tokenizer=tokenizer,
        messages=messages,
        max_new_tokens=8192,
        json_mode=True,
        enable_thinking=False,  # 只要纯 JSON，避免思考文字混入导致解析失败
    )

    content = _prompt_cleaner.sub("", content).strip()

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        extracted = extract_json_object(content)
        if extracted is None:
            raise ValueError(f"无法从 LLM 输出中提取 JSON。原始输出前 200 字符:\n{content[:200]}")
        data = json.loads(extracted)

    arc = EmotionArc.from_dict(data)
    if title:
        arc.story_title = title

    if len(arc.arc_points) < 3:
        raise ValueError(f"采样点数量不足: {len(arc.arc_points)}，预期 ≥3")

    return arc
