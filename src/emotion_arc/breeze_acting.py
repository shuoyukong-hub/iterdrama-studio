"""Compile a Breeze performance without inserting direction into dialogue.

Use the model's delivery when available. Conservative cue templates for old or
incomplete plans never forward an explanation, a stage note or another line.
"""
from __future__ import annotations

import re
from copy import deepcopy

from .breeze_direction import EMOTION

# First match wins. The words in a rationale identify a cue, never spoken copy.
CUES = (
    (r"祝福|祝贺|祝愿", "给对方送上祝福", "称呼放轻，祝词明亮亲切，后半句放松"),
    (r"坦白|坦言", "谨慎说出实情", "称呼后稍停，原因说清，最后一句压低收住"),
    (r"打圆场", "缓和争执", "日常音量接话，建议处略抬，最后一句清楚落稳"),
    (r"无奈接受", "勉强答应", "起音轻，答应后稍停，托付时放缓"),
    (r"焦急|着急|急切|迫切", "急于得到回应", "起句急切，关键词说清，句尾留给对方回答"),
    (r"犹豫|迟疑|斟酌", "试探对方的反应", "开口前稍停，先轻后稳，疑问处略上扬"),
    (r"道歉|认错|歉意|愧疚", "向对方道歉", "认错时声音放轻，句尾落稳"),
    (r"回避|不愿|隐瞒|婉拒", "委婉结束话题", "前半句客气，随后收住语气，句尾不拖长"),
    (r"愤怒|生气", "表达不满", "起音有力，重音短促，句尾收紧，不要喊叫"),
    (r"低落|沮丧|失落|失望|难过|伤心", "说出心里的失落", "声音稍低，重音后轻轻落下，气息保持平稳"),
    (r"紧张|不安|心虚|忐忑", "谨慎说明情况", "开头稍有迟疑，关键处咬字清楚，结尾收紧"),
    (r"澄清|更正|否认|反驳", "澄清误会", "紧接上句，先强调否定或转折，说明时放稳"),
    (r"追问|质问|指责", "追问对方", "问句起音明确，第二个重音再加力，不喊叫"),
    (r"惊讶|意外|惊喜|震惊", "确认刚听到的消息", "先短促抬高语调，再放慢确认，避免夸张吸气"),
    (r"释然|放松|放心|如释重负", "让对方安心", "开头轻一点，后半句逐渐松下来"),
    (r"感谢|道谢|感激", "表达感谢", "致谢时轻轻落音，语尾留一点温度"),
    (r"叮嘱|提醒|指引|嘱咐", "提醒对方注意要点", "分清层次，把要紧的词咬实，句尾平稳"),
    (r"开心|欣喜|兴奋|高兴|喜悦", "分享好消息", "起音明亮，重音短而清楚，收尾放松"),
    (r"询问|请求|问价", "向对方确认", "关键词后稍留余地，末尾微扬"),
    (r"解释|说明|告知|确认", "说明事情原委", "先交代要点，分句自然衔接，陈述句尾下落"),
)
POSITIVE = re.compile(r"欣喜|喜悦|开心|高兴|欢快|轻快|积极|明快|愉快|兴奋|喜气|笑意")
NEGATIVE = re.compile(r"悲伤|难过|低落|伤心|沮丧|悲痛|哀伤|悲凉|失落|哽咽")
SUBTEXT = re.compile(r"强颜|强装|假装|掩饰|故作|反讽|讽刺|苦笑|含泪|忍泪|悲喜|强忍|压住|装作|带泪|表面|内心")
PACE = re.compile(r"语速(?:稍慢|偏慢|较慢|略慢|缓慢|稍快|偏快|较快|略快|快|慢|适中|正常|平稳|中等)[，,。 ]*")
STYLE_FIELDS = ("emotion", "intensity", "speed", "intention", "delivery",
                "emphasis", "pauses", "action", "action_offset")


def _without_negations(text):
    return re.sub(r"(?:不是|没有|并不|并非|不要|避免|别|不)(?:太|很|再|那么|过于|显得|带有)?"
                  rf"(?:{POSITIVE.pattern}|{NEGATIVE.pattern}|紧张|着急|焦急|不安|惊讶)", "", text)


def _positive(text):
    return bool(POSITIVE.search(_without_negations(text)))


def _focus(text):
    """Choose only verbatim excerpts. A short interjection needs no extra stress."""
    for m in re.finditer(r"“([^”]{2,6})”|「([^」]{2,6})」", text):
        focus = m[1] or m[2]
        if not re.search(r"[a-zA-Z]", focus):
            return [focus]
    for m in re.finditer(r"[\u3400-\u9fff\d]{2,}", text):
        token = m[0]
        salient = re.search(r"生日快乐|对不起|对不住|没关系|怎么办|没想到|来不及|"
                            r"个人原因|照顾|不想|没有|不是|别担心|放心|谢谢|终于|到底|凭什么|为什么|什么时候|"
                            r"周[一二三四五六日天]|[零一二两三四五六七八九十\d]+点", token)
        if salient:
            return [salient[0]]
    return []


def _fallback(row):
    reason = _without_negations(row.get("reason", ""))
    if re.match(r"^(?:那|嗯|我|可是)?(?:…|\.\.\.)", row["text"]) and "？" in row["text"]:
        return "犹豫后试探另一种可能", "开口轻，省略号处迟疑，问句末尾小幅上扬"
    for pattern, intention, delivery in CUES:
        if re.search(pattern, reason):
            return intention, delivery
    if "？" in row["text"] or "?" in row["text"]:
        return "等待回应", "问句末尾略抬，给对方留下接话的空间"
    if row["text"].endswith(("！", "!")):
        return "强调这句话", "起音果断，重音后收住，不要喊叫"
    return "把意思说清", "按短句自然连读，最后一个实词说清再收音"


def missing_cues(rows, story, start):
    return [start+i+1 for i, r in enumerate(rows)
            if story.segments[start+i].type == "dialogue" and
            (not r.get("delivery", "").strip() or not r.get("intention", "").strip())]


def _reconcile(row, notes):
    """Explicitly mixed emotions stay intact. No automatic sentiment from text alone."""
    tone = _without_negations(row["delivery"])
    intent = row["intention"]
    reason = row.get("reason", "")
    body = _without_negations(" ".join([tone, intent, reason]))
    if row["emotion"] == "neutral" and re.search(r"低落|着急|焦急|急切|紧张|不安|失望|惊讶|意外|欣喜|犹豫|愤怒|生气", body):
        row["specific_tone"] = True
    if SUBTEXT.search(body):
        notes.append("保留明确的潜台词，请复听")
        return
    greeting = bool(re.search(r"祝福|祝贺", body) or re.search(r"生日快乐|新年快乐|恭喜", row["text"]))
    warm = _positive(tone) or (greeting and bool(re.search(r"温暖|亲切|明亮|积极|笑意", body)))
    low = bool(NEGATIVE.search(tone))
    if warm and low:
        raise ValueError(f"第 {row['index']} 段表演方向相反，请明确主情绪或潜台词")
    old = row["emotion"]
    if old in ("sad", "angry", "fearful", "disgusted") and warm and greeting:
        row["emotion"] = "happy"
        row["intensity"] = min(.64, row["intensity"])
    elif old == "sad" and warm:
        row["emotion"] = "happy"
    elif old == "happy" and low:
        row["emotion"] = "sad"
    elif (row["emotion"] in ("angry", "fearful", "disgusted") and warm) or (
            row["emotion"] == "surprised" and low):
        notes.append("情绪和演法可能包含转折，请复听")
    if old != row["emotion"]:
        notes.append(f"情绪与演法冲突，按本句意图由{EMOTION[old]}调整为{EMOTION[row['emotion']]}")
    if row.get("action") == "laughs" and row["emotion"] == "sad":
        notes.append("悲伤中的笑声需复听")


def prepare_line(source, scene, *, expressive, recorded=None):
    """Produce a new row. Rebinding an unchanged saved plan must be idempotent."""
    row = dict(source, voice_scene=scene)
    if not expressive or row["speaker"] == "narrator":
        return row
    if row.get("reason") == "保守基线" and not row.get("manual_acting"):
        return row
    frame = scene.get("timeline", {})
    manual = row.get("manual_acting", False)
    previous = source.get("acting_audit", {})
    def style(data):
        return {k:deepcopy(data[k]) for k in STYLE_FIELDS if k in data}

    # Rebind the original proposal only when the previous result is unchanged.
    # A hand-edited JSON plan takes priority just like a workbench edit.
    if not manual and isinstance(previous, dict) and "resolved" in previous:
        if previous["resolved"] != style(source):
            row["manual_acting"] = manual = True
        else:
            for key in STYLE_FIELDS:
                row.pop(key, None)
            row.update(style(previous["input"]))
    raw = style(row)
    notes = []
    row.pop("specific_tone", None)
    if scene["channel"] == "playback":
        if recorded is not None and not manual:
            for k in STYLE_FIELDS:
                if k in recorded:
                    row[k] = recorded[k]
            notes.append("沿用已绑定录音的演法")
        elif recorded is None and frame.get("source") != "linked":
            notes.append("无可确认的原录音，按录制当时的语境独立处理")
    if not manual:
        default_intent, default_delivery = _fallback(row)
        for key, default in (("intention", default_intent), ("delivery", default_delivery)):
            if not row.get(key, "").strip():
                row[key] = default
                notes.append("规则补充" + ("意图" if key == "intention" else "演法"))
        if not row.get("emphasis"):
            row["emphasis"] = _focus(row["text"])
            if row["emphasis"]:
                notes.append("原文提取重音")
        stripped = PACE.sub("", row["delivery"]).strip("，。 ")
        if stripped != row["delivery"].strip("，。 "):
            notes.append("语速按最终数值下发")
            row["delivery"] = stripped or default_delivery
        if recorded is None:
            if frame.get("source") != "linked":
                _reconcile(row, notes)
        elif recorded.get("specific_tone"):
            row["specific_tone"] = True
    else:
        notes.append("保留用户指定演法")
    row["acting_audit"] = dict(input=raw, resolved=style(row), notes=notes, scope=frame.get("source", "present"))
    return row


def prepare_plan(plan, scenes, *, expressive=True):
    by_id, result = {}, []
    for row, scene in zip(plan, scenes, strict=True):
        ref = scene.get("timeline", {}).get("recorded_at")
        recorded = by_id.get(ref)
        item = prepare_line(row, scene, expressive=expressive, recorded=recorded)
        item.pop("replay_of", None)
        if (recorded and scene["channel"] == "playback" and not item.get("manual_acting")
                and recorded["speaker"] == row["speaker"] and recorded["text"] == row["text"]
                and recorded.get("voice") == row.get("voice")):
            item["replay_of"] = ref
        by_id[scene["segment_id"]] = item
        result.append(item)
    return result
