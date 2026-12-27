"""Small, offline decisions shared by navigation and the synthesis preflight."""

from __future__ import annotations

from local_speech import local
from studio_data import current_score, display, media_file


def speakers(project, index=-1):
    rows = project["story"]["segments"]
    if index >= 0:
        rows = [rows[index]]
    return list(dict.fromkeys(r["speaker"] for r in rows if r["text"].strip()))


def voice_gaps(project, cfg, bank, index=-1):
    """Check only speakers actually heard, before opening the TTS service."""
    if not local(cfg):
        return {}
    entries = bank.entries()
    bindings = project.get("local_voices", {})
    gaps = {}
    for speaker in speakers(project, index):
        key = bindings.get(speaker)
        info = entries.get(key)
        if not info:
            gaps[speaker] = "未选参考音"
        elif not bank.path(key).is_file():
            gaps[speaker] = "录音文件缺失"
        elif cfg["tts_engine"] == "breeze" and not (info.get("transcript") or "").strip():
            gaps[speaker] = "缺少录音原文"
    return gaps


def describe_gaps(gaps):
    return "、".join(display(name) + "（" + reason + "）" for name, reason in gaps.items())


def next_step(project, cfg, bank, folder, page):
    """Return a navigation target only. Never start a paid or destructive task."""
    if not project or page in (0, 7):
        return None
    rows = project["story"]["segments"]
    if not rows:
        return 1, "创作配置", "填写梗概后生成初稿，也可以在剧本编辑中手工录入。"
    if any(not s["text"].strip() for s in rows):
        return 2, "补全空白台词", "请先补全或删除空白片段。"
    if page < 3 and current_score(project) is None:
        return 3, "反馈评审", "检查本稿的硬要求和八维评分，也可手工审稿后直接选声。"
    if media_file(project, folder):
        return 6, "复听整剧", "检查整剧和字幕时间轴，确认后从上方导出作品。"
    gaps = voice_gaps(project, cfg, bank)
    if gaps:
        return 5, f"补齐音色（{len(gaps)}）", describe_gaps(gaps)
    if project.get("plan"):
        return 6, "试听与合成", "核对当前演绎，试听单句后再确认合成。"
    return 6, "规划演绎", "可规划全剧情绪曲线，也可以直接使用中性演绎。"
