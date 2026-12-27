from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Tuple

FILLER_MAP: Dict[str, List[str]] = {
    "THINK": ["嗯……", "让我想想……", "那个……", "怎么说呢……", "我想想啊……"],
    "HESITATE": ["呃……", "这个嘛……", "我不太确定……", "怎么说……", "就是……"],
    "SURPRISE": ["诶？", "啊？", "等等！", "什么？", "不会吧？"],
    "HAPPY": ["哈哈！", "太好了！", "真的？", "哇！", "有意思！"],
    "SIGH": ["唉……", "算了吧……", "也是……", "没办法……"],
    "AGREE": ["嗯。", "对啊。", "也是。", "没错。"],
    "ANGRY": ["哼。", "你……", "够了。", "行啊。"],
}

EMOTION_TO_DISFLUENCY: Dict[str, List[str]] = {
    "happy":     ["HAPPY", "AGREE", "THINK"],
    "sad":       ["SIGH", "HESITATE"],
    "angry":     ["ANGRY", "SURPRISE"],
    "surprised": ["SURPRISE"],
    "fearful":   ["HESITATE", "THINK"],
    "neutral":   ["THINK", "AGREE", "HESITATE"],
    "disgusted": ["SIGH", "SURPRISE"],
}

INTENSITY_THRESHOLD = 0.3
MAX_FILLER_RATIO = 0.08
MIN_FILLER_RATIO = 0.03

TAG_PREFIX = "[DISFLUENCY:"
TAG_SUFFIX = "]"


def make_tag(disfluency_type: str) -> str:
    return f"{TAG_PREFIX}{disfluency_type}{TAG_SUFFIX}"


def has_tag(text: str) -> bool:
    return TAG_PREFIX in text


def resolve_tag(text: str, rng: Optional[random.Random] = None) -> str:
    rng = rng or random
    def _replace(m: re.Match) -> str:
        dt = m.group(1)
        pool = FILLER_MAP.get(dt, ["……"])
        return rng.choice(pool)
    return re.sub(r"\[DISFLUENCY:(\w+)\]", _replace, text)


def insert_filler(text: str, filler: str, rng: random.Random) -> str:
    m = re.search(r"[，；,;]", text)
    if m and rng.random() < 0.5:
        pos = m.end()
        return text[:pos] + filler + text[pos:]
    return filler + text


def _choose_disfluency_type(emotion: str, rng: random.Random) -> Optional[str]:
    candidates = EMOTION_TO_DISFLUENCY.get(emotion, ["THINK"])
    return rng.choice(candidates)


def inject_disfluencies(
    arc_params: Optional[List[Tuple[str, float, str]]],
    segment_types: List[str],
    seed: int = 42,
) -> List[Optional[str]]:
    """arc_params 为 None 时（无弧线条件，如逐句语义或无情绪），
    退化为全 neutral 中等强度，使语气词注入不依赖情绪弧线。"""
    rng = random.Random(seed)
    n = len(segment_types)
    if arc_params is None:
        arc_params = [("neutral", 0.5, "normal")] * n
    total_segments = n

    candidates = []
    for i in range(n):
        if segment_types[i] != "dialogue":
            continue
        emotion, intensity, _ = arc_params[i]
        if intensity >= INTENSITY_THRESHOLD:
            candidates.append((i, emotion, intensity))

    if not candidates:
        return [None] * n

    # 先洗牌再按强度排序：强度并列时（如全 neutral）随机打破平局，避免偏向前排片段
    rng.shuffle(candidates)
    candidates.sort(key=lambda x: x[2], reverse=True)

    target_min = max(1, int(total_segments * MIN_FILLER_RATIO))
    target_max = max(target_min, int(total_segments * MAX_FILLER_RATIO))
    target_count = rng.randint(target_min, target_max)
    target_count = min(target_count, len(candidates))

    selected_indices: set = set()
    for idx, emotion, _ in candidates[:target_count]:
        selected_indices.add(idx)

    result: List[Optional[str]] = [None] * n
    last_filled = -3
    last_filler_text = ""
    for idx in sorted(selected_indices):
        if idx - last_filled < 3:
            continue
        emotion, _, _ = arc_params[idx]
        dtype = _choose_disfluency_type(emotion, rng)
        if dtype:
            pool = FILLER_MAP.get(dtype, ["……"])
            # 去重：避免连续两句抽到同一个语气词
            filtered = [f for f in pool if f != last_filler_text]
            if not filtered:
                filtered = pool
            chosen = rng.choice(filtered)
            result[idx] = chosen
            last_filled = idx
            last_filler_text = chosen

    return result


def get_segment_types(segments) -> List[str]:
    return [seg.type for seg in segments]


def get_arc_params_from_driver(driver_output: List[Tuple[str, float, str]]) -> List[Tuple[str, float, str]]:
    return driver_output
