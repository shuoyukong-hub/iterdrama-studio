"""机械可判定的 gold error 检测 + ERR / Issue Resolution / Regression 统计。

按已知错误类型统计可直接检查的缺陷，便于比较修订前后的变化。

5 类 Known Failure Cases:
  1. telling        —— 第一人称情绪直陈(我害怕/我愧疚/我舍不得...)
  2. voice_collapse —— 角色台词长度趋同(缺乏声音差异)
  3. showing        —— 旁白用心理动词+情绪词直接解释(telling > showing)
  4. exposition     —— 旁白直接交代秘密/真相(direct exposition)
  5. long_dialogue  —— 超长对白(>40 字,TTS 气口风险)
"""
from __future__ import annotations

import re
from typing import Any, Dict, List


def _segs(segments: List[Any]) -> List[Dict[str, str]]:
    """兼容 Segment 对象或 dict。"""
    out = []
    for s in segments:
        if isinstance(s, dict):
            out.append({
                "type": s.get("type", ""),
                "speaker": s.get("speaker", ""),
                "text": s.get("text", ""),
            })
        else:
            out.append({
                "type": getattr(s, "type", ""),
                "speaker": getattr(s, "speaker", ""),
                "text": getattr(s, "text", ""),
            })
    return out


def detect_telling(segments: List[Any]) -> List[Dict[str, Any]]:
    """Case 1: 第一人称情绪直陈。"""
    pat = re.compile(
        r"我(很|太|好|真的|再也|就是)?(害怕|怕|愧疚|后悔|伤心|难过|舍不得|绝望|恐惧|孤独|自责)"
    )
    out = []
    for i, s in enumerate(_segs(segments), 1):
        if pat.search(s["text"]):
            out.append({"type": "telling", "segment": i, "text": s["text"][:40]})
    return out


def detect_voice_collapse(segments: List[Any]) -> List[Dict[str, Any]]:
    """Case 2: 角色台词长度趋同(voice collapse)。"""
    segs = _segs(segments)
    by_speaker: Dict[str, List[int]] = {}
    for s in segs:
        if s["type"] == "dialogue" and s["speaker"] not in ("narrator", "narration", ""):
            by_speaker.setdefault(s["speaker"], []).append(len(s["text"]))
    avgs = {sp: sum(v) / len(v) for sp, v in by_speaker.items() if len(v) >= 2}
    if len(avgs) < 2:
        return []
    vals = list(avgs.values())
    spread = max(vals) - min(vals)
    if spread < 5:  # 平均台词长度极差 <5 字 → 声音趋同
        return [{
            "type": "voice_collapse",
            "segment": None,
            "text": f"平均台词长度极差 {spread:.1f} 字: "
                    + ", ".join(f"{k}={v:.1f}" for k, v in avgs.items()),
        }]
    return []


def detect_showing(segments: List[Any]) -> List[Dict[str, Any]]:
    """Case 3: 旁白用心理动词+情绪词直接解释(telling > showing)。"""
    pat = re.compile(
        r"(感到|觉得|意识到|明白|知道|发现|涌起)[^，。；]{0,12}(愧疚|害怕|恐惧|后悔|难过|伤心|孤独|自责|绝望)"
    )
    out = []
    for i, s in enumerate(_segs(segments), 1):
        if s["type"] in ("narration", "narrator"):
            if pat.search(s["text"]):
                out.append({"type": "showing", "segment": i, "text": s["text"][:40]})
    return out


def detect_exposition(segments: List[Any]) -> List[Dict[str, Any]]:
    """Case 4: 旁白直接交代秘密/真相(direct exposition)。"""
    pat = re.compile(r"(原来|其实|真相是|实际上|谁也不知道|没人知道|直到后来)")
    out = []
    for i, s in enumerate(_segs(segments), 1):
        if s["type"] in ("narration", "narrator") and pat.search(s["text"]):
            out.append({"type": "exposition", "segment": i, "text": s["text"][:40]})
    return out


def detect_long_dialogue(segments: List[Any]) -> List[Dict[str, Any]]:
    """Case 5: 超长对白(>40 字,TTS 气口风险)。"""
    out = []
    for i, s in enumerate(_segs(segments), 1):
        if s["type"] == "dialogue" and len(s["text"]) > 40:
            out.append({
                "type": "long_dialogue",
                "segment": i,
                "text": f"{len(s['text'])}字: {s['text'][:30]}",
            })
    return out


def count_errors(segments: List[Any]) -> Dict[str, List[Dict[str, Any]]]:
    """对一段稿跑全部 5 类判定,返回 {error_type: [error, ...]}。"""
    return {
        "telling": detect_telling(segments),
        "voice_collapse": detect_voice_collapse(segments),
        "showing": detect_showing(segments),
        "exposition": detect_exposition(segments),
        "long_dialogue": detect_long_dialogue(segments),
    }


def total_errors(segments: List[Any]) -> int:
    return sum(len(v) for v in count_errors(segments).values())


def error_recovery_rate(g0_segments: List[Any], g2_segments: List[Any]) -> float:
    """ERR = (|E0| - |E2|) / |E0|。G2 修掉了多少 G0 的 error。"""
    e0, e2 = total_errors(g0_segments), total_errors(g2_segments)
    if e0 == 0:
        return 0.0
    return round((e0 - e2) / e0, 4)


def regression_count(g0_segments: List[Any], g2_segments: List[Any]) -> int:
    """Regression:feedback 后 G2 相对 G0 新增的 error 数。"""
    e0 = count_errors(g0_segments)
    e2 = count_errors(g2_segments)
    added = 0
    for typ in e0:
        added += max(0, len(e2[typ]) - len(e0[typ]))
    return added


def count_audio_errors(segments: List[Any]) -> int:
    """客观 audio-critical error 计数(机械判定),用于 No-Op Gate。

    目前以超长对白(long_dialogue)为代表——它是唯一稳定触发、且进入 TTS 后会被
    放大的 audio error。返回 0 表示没有值得修订的 audio 问题。
    """
    return len(detect_long_dialogue(segments))


def count_story_errors(segments: List[Any]) -> int:
    """客观 story-critical error 计数(非 audio 的 gold error)。

    = telling + voice_collapse + showing + exposition,用于版本选择的第二优先级。
    """
    return (len(detect_telling(segments))
            + len(detect_voice_collapse(segments))
            + len(detect_showing(segments))
            + len(detect_exposition(segments)))
