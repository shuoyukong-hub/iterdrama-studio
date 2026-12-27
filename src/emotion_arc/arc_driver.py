from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .arc_predictor import ArcPoint, EmotionArc


# 语速三档 → 连续速度值（用于平滑插值，避免 t=0.5 处硬切换）
RATE_TO_VALUE = {"slow": 0.85, "normal": 1.0, "fast": 1.18}

# 情绪过渡带宽度：左右弧点情绪不同时，中点附近回退 neutral 的比例
EMOTION_TRANSITION_BAND = 0.4


def _interpolate_float(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _value_to_rate(value: float) -> str:
    """连续速度值归一到 slow/normal/fast（按最近档位，边界取相邻档中点）。"""
    if value < 0.925:
        return "slow"
    if value < 1.09:
        return "normal"
    return "fast"


def _find_bracket(
    position_pct: float, arc_points: List[ArcPoint]
) -> Tuple[ArcPoint, ArcPoint, float]:
    if position_pct <= arc_points[0].position_pct:
        return arc_points[0], arc_points[0], 0.0
    if position_pct >= arc_points[-1].position_pct:
        return arc_points[-1], arc_points[-1], 0.0

    for i in range(len(arc_points) - 1):
        left = arc_points[i]
        right = arc_points[i + 1]
        if left.position_pct <= position_pct <= right.position_pct:
            span = right.position_pct - left.position_pct
            t = (position_pct - left.position_pct) / span if span > 0 else 0.0
            return left, right, t

    return arc_points[0], arc_points[-1], position_pct


def sample_arc_at_position(
    position_pct: float, arc: EmotionArc
) -> Tuple[str, float, str]:
    left, right, t = _find_bracket(position_pct, arc.arc_points)

    # 情绪：离散标签无法线性插值。左右情绪不同时，中点附近回退 neutral 过渡带，
    # 避免相邻句子从 angry 直接跳到 calm（"忽高忽低"）。
    if left.emotion == right.emotion:
        emotion = left.emotion
    else:
        half = EMOTION_TRANSITION_BAND / 2
        if t < 0.5 - half:
            emotion = left.emotion
        elif t > 0.5 + half:
            emotion = right.emotion
        else:
            emotion = "neutral"

    intensity = _interpolate_float(left.intensity, right.intensity, t)
    if left.emotion != right.emotion:
        dip = 1.0 - 0.4 * (1.0 - abs(t - 0.5) * 2)
        intensity *= dip

    # 语速：先映射到连续值再线性插值，最后归一到 slow/normal/fast，
    # 消除 t=0.5 处的硬切换（slow 直接变 fast → slow→normal→fast 渐进）。
    speed_value = _interpolate_float(
        RATE_TO_VALUE.get(left.speech_rate, 1.0),
        RATE_TO_VALUE.get(right.speech_rate, 1.0),
        t,
    )
    speech_rate = _value_to_rate(speed_value)

    return emotion, round(intensity, 2), speech_rate


def drive_segments_with_arc(
    arc: EmotionArc,
    segment_lengths: List[int],
) -> List[Tuple[str, float, str]]:
    if not segment_lengths:
        return []

    total = sum(segment_lengths) or 1
    results, cum = [], 0
    for length in segment_lengths:
        center = (cum + length / 2) / total
        results.append(sample_arc_at_position(center, arc))
        cum += length

    return results


def build_semantic_from_arc(
    emotion: str, intensity: float, speech_rate: str
) -> Dict[str, Any]:
    return {
        "emotion": emotion,
        "emotion_intensity": intensity,
        "speech_rate": speech_rate,
        "tone": _tone_for_emotion(emotion),
        "context_note": f"Arc-driven: {emotion} @ {intensity:.2f}",
    }


def _tone_for_emotion(emotion: str) -> str:
    mapping = {
        "neutral": "平稳",
        "happy": "轻快明亮",
        "sad": "低沉缓慢",
        "angry": "激烈短促",
        "surprised": "突然升高",
        "fearful": "颤抖不安",
        "disgusted": "厌恶排斥",
    }
    return mapping.get(emotion, "平稳")
