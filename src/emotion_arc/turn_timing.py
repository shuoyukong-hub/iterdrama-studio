"""Choose a desired active-speech gap. Both mixers subtract existing silence."""
from __future__ import annotations

import math
import re


def _cut(a, b):
    def anchor(row):
        return row.get("voice_scene", {}).get("timeline", {}).get("cut")
    return a.get("scene_id") != b.get("scene_id") or anchor(a) != anchor(b)


def boundary(a, b, pause, *, turn_gap=None, narrator_gap=None, fixed=False):
    """Times are seconds at the last subclause only. Never reduce a planned pause."""
    if b is None:
        return "end", pause
    if fixed or a.get("pause_locked"):
        return "manual", pause
    same = a["speaker"] == b["speaker"]
    narration = "narrator" in (a["speaker"], b["speaker"])
    floor = narrator_gap if narration else turn_gap
    if floor is not None:
        return ("same", pause) if same else ("configured", max(pause, floor))
    if _cut(a, b):
        return "transition", max(.95, pause)
    if same:
        return "same", pause
    left, right = a.get("text", "").strip(), b.get("text", "").strip()
    if not left or not right:
        return "unspecified", max(.92 if narration else .72, pause)
    if narration:
        if b.get("voice_scene", {}).get("channel") == "playback":
            return "playback", max(.7, pause)
        return "narration", max(.52 if b["speaker"] == "narrator" else .58, pause)

    # Use actions and vocal cues, never a free-form analyst's private rationale.
    cue = b.get("delivery", "")
    if re.search(r"^(?:嗯|呃|那|我|这|可是|等等)?(?:……|…|\.\.\.)", right) or re.search(
            r"迟疑|斟酌|犹豫|停一拍再|开口前稍停", cue):
        return "hesitate", max(.72, pause)
    if re.search(r"抢答|打断|立即接|急切|紧接|急促", cue) or (
            b.get("emotion") in ("angry", "surprised") and re.search(r"[？！!?]", left+right)):
        return "quick", max(.22, pause)
    if re.search(r"道歉|安慰|难以开口|歉意", cue) or re.match(r"对不起|对不住|抱歉", right):
        return "reflect", max(.62, pause)
    if left.rstrip('”」』"').endswith(("?", "？")):
        return "answer", max(.36, pause)
    return "exchange", max(.43, pause)


def apply_timing(plan, queue, *, turn_gap=None, narrator_gap=None):
    if len(plan) != len(queue) or any(not items for items in queue):
        raise ValueError("演绎计划与配音队列数量不一致")
    for value in (turn_gap, narrator_gap):
        if value is not None and (type(value) not in (float, int)
                or not math.isfinite(value) or not 0 <= value <= 2):
            raise ValueError("换人间隔须为 0 到 2 秒的有限数字")
    for i, (row, parts) in enumerate(zip(plan, queue)):
        last = parts[-1]
        before = last["pause"]
        kind, target = boundary(row, plan[i+1] if i+1 < len(plan) else None, before,
                                turn_gap=turn_gap, narrator_gap=narrator_gap,
                                fixed=last.get("pause_override", False))
        last.update(pause=target, timing=dict(kind=kind, requested_s=before, target_s=target))


def desktop_mix_plan(plan, records):
    """Keep the editable plan intact. Give desktop's 32 kHz mixer the same targets."""
    queue = [[dict(pause=r["pause_after_s"])] for r in plan]
    apply_timing(plan, queue)
    mixed = []
    for row, parts, rec in zip(plan, queue, records, strict=True):
        rec["timing"] = parts[0]["timing"]
        # The shared mixer otherwise adds a second, fixed scene rule.
        mixed.append(dict(row, pause_after_s=parts[0]["pause"], scene_id=0))
    return mixed
