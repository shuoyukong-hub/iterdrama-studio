"""Translate a validated performance plan into Breeze text and direction."""
from __future__ import annotations

import re

EMOTION = {
    "neutral": "平静自然", "happy": "欣喜", "sad": "难过",
    "angry": "生气", "surprised": "意外", "fearful": "不安", "disgusted": "反感",
}
EVENTS = {"sighs": "[叹气]", "laughs": "[笑]"}
BOUNDARY = re.compile(r'([。！？；…]+[”’」』】）]*|[，、：])')


def direction(row):
    """Keep style outside spoken text. Emotion intensity is not CFG."""
    narrator = row["speaker"] == "narrator"
    pace = "稍慢" if row["speed"] < .97 else ("略快" if row["speed"] > 1.03 else "适中")
    if narrator:
        return "延续参考音色，用平实温和的讲述口吻，节奏舒展，清晰自然地叙述，保持旁白的距离感。"
    shade = EMOTION[row["emotion"]]
    if row["emotion"] != "neutral":
        degree = "流露出一点" if row["intensity"] < .36 else (
            "带着明显的" if row["intensity"] >= .72 else "带着克制的")
        shade = degree + shade
    parts = ["独自用参考音色说话，声音清晰"]
    if not (row.get("specific_tone") and row["emotion"] == "neutral"):
        parts.append(shade)
    parts.append("语速" + pace)
    if row.get("voice_scene"):
        from .voice_scene import cues
        parts.extend(cues(row["voice_scene"]))
    for name in ("intention", "delivery"):
        if row.get(name):
            parts.append(row[name].strip().rstrip("。，"))
    if row.get("emphasis"):
        parts.append("自然强调" + "、".join("「"+s+"」" for s in row["emphasis"]))
    if row.get("action") == "gasps":
        parts.append("用短促的吸气感表达意外")
    return "。".join(parts) + "。"


CLOSING = re.compile(r"""[\s，、。！？；：,.!?;:…—”’」』】）》)\]"]+""")
SPEECH = re.compile(r"\w", re.UNICODE)


def aligned_pauses(text, pauses):
    """Move a proposed pause past punctuation. Merge collisions, never cut punctuation alone."""
    result = {}
    for p in sorted(pauses, key=lambda x: x["offset"]):
        offset = p["offset"]
        if type(offset) is not int or not 0 < offset < len(text):
            raise ValueError("句内停顿位置越界")
        tail = CLOSING.match(text, offset)
        end = tail.end() if tail else offset
        if end == len(text) or not SPEECH.search(text, 0, end) or not SPEECH.search(text, end):
            continue
        result[end] = max(p["seconds"], result.get(end, 0))
    return result


def _auto_breaks(text, a, b, limit):
    """Split long lines by punctuation; do not split inside quotes or words if avoidable."""
    while b - a > limit:
        matches = list(BOUNDARY.finditer(text, a, a+limit))
        valid = [m for m in matches if m.end()-a >= 10 and b-m.end() >= 6
                 and not CLOSING.match(text, m.end()) and SPEECH.search(text, m.end(), b)]
        if valid:
            m = min(valid, key=lambda x: (0 if x[0][0] in "。！？；…" else 1, abs(x.end()-a-limit*.73)))
            a = m.end()
            yield a, .31 if m[0][0] in "。！？；…" else .17
        else:
            end = a + limit
            while end > a and (CLOSING.match(text, end) or not SPEECH.search(text, end, b)):
                end -= 1
            if end <= a or not SPEECH.search(text, a, end):
                raise ValueError("标点过长，无法切分为可朗读的子句")
            a = end
            yield a, .08


def _rhythm(text, start, end, emphasis):
    """Prefer complete thoughts, not a separate model call for every comma."""
    while end-start > 72:
        inside = 0
        choices = []
        for i in range(start, end-1):
            c = text[i]
            if c in "“「『（【《":
                inside += 1
            if c in "”」』）】》":
                inside = max(0,inside-1)
            if inside or c not in "。！？；，!?;":
                continue
            k = i+1
            tail = CLOSING.match(text,k)
            k = min(tail.end(),end) if tail else k
            if k-start < 20 or end-k < 18 or k-start > 63:
                continue
            if any(m.start() < k < m.end() for word in emphasis
                   for m in re.finditer(re.escape(word), text)):
                continue
            pivot = re.match(r"但是|可是|不然|再说|所以|原来|不过|可你|现在|其实|我告诉你|这个原因",text[k:end])
            if c == "，" and not pivot:
                continue
            aim = min(46, (end-start)/2)
            score = abs(k-start-aim) + (7 if c == "，" else 0) - (4 if pivot else 0)
            choices.append((score, k, .15 if c=="，" else .21))
        if not choices:
            break
        _,start,gap = min(choices)
        yield start,gap


def _contour(text):
    """Prefer a continuous read when the whole turn fits comfortably."""
    if re.search(r"[？！!?].*[？！!?]", text):
        return "和对方说话，连续的问句轻重有别，最后一句才收住"
    if re.search(r"不是|不然|但是|可是|其实|不过|并非", text):
        return "像当面解释，前后有对比，重点说清，其余顺口带过"
    if re.search(r"因为|所以|原因|才是|之所以", text):
        return "像当面交谈，讲到原因时稍放慢，句尾清楚连贯"
    if re.search(r"[？?][”」]*$",text):
        return "先交代前因，最后的问题面向对方，前紧后松"
    return "像平时说话一样，开头自然，中间顺势连读，收尾放松"


def _beat(piece, first, last):
    """One short, local note per beat. Quoted words stay in the source text."""
    s = piece.strip().rstrip('”」』）')
    if s.endswith(("？","?")):
        return "像当面追问，落在最后一个问题上" if last else "问到关键处轻挑，话意接下句"
    if re.match("但是|可是|不然|再说|所以|不过|可你|现在|原来|其实",s):
        return "转折处加一点力度，后半句顺势说完"
    if last:
        return "把最后的意思说给对方听，尾字落稳"
    if first:
        return "像当面接话，开头自然，话意留给下句"
    return "顺着上句连贯说下去，分清主次"


def _local_direction(row, piece, start, end, rhythmic):
    local = dict(row, emphasis=[w for w in row.get("emphasis",[]) if w in piece])
    if not row.get("manual_acting") and (start > 0 or end < len(row["text"])):
        # Another clause's emphasis must not be mentioned to the synthesizer.
        if local["emphasis"] or row.get("emphasis"):
            local["delivery"] = re.sub(r"[，,]?重音(?:放)?在[“「『].*$", "", row.get("delivery",""))
        if re.fullmatch(r"[啊呀哦唉嗯哎诶哇哈][！？?!…]+",piece.strip()):
            local["delivery"] = "短促回应，尾音略抬" if re.search("[？?]",piece) else "简短回应，干净收音"
        elif start and re.fullmatch(r"[啊呀哦唉嗯哎诶哇哈][！？?!…]+",row["text"][:start].strip()):
            local["delivery"] = re.sub("先是.{1,8}?[，,]然后转为","",local.get("delivery","")) + "，正声连贯说完，语尾收住"
    if rhythmic and start == 0 and end == len(row["text"]):
        local["delivery"] = "，".join(filter(None,[local.get("delivery","").strip("。， "),_contour(piece)]))
    elif rhythmic:
        # Don't repeat the entire director's start-to-finish gesture every time.
        cue = local.get("delivery","")
        if start:
            cue = re.sub(r"^(?:起音|起句|开头|开口|称呼)[^，。]*[，。]?", "", cue)
        if end < len(row["text"]):
            cue = re.sub(r"(?:，|^)(?:最后一句|句尾|结尾|收尾|尾音)[^，。]*", "", cue)
        if start and "紧接上句" in cue:
            cue = re.sub("紧接上句，?(先强调否定或转折，?)?","",cue)
        local["delivery"] = "，".join(filter(None, [cue.strip("。， "),_beat(piece, start==0, end==len(row["text"]))]))
    return direction(local)


def phrases(row, *, limit=88, adaptive=True):
    """Source offsets always refer to unmodified Unicode characters, before event insertion."""
    if not 16 <= limit <= 240:
        raise ValueError("断句字数应在 16 与 240 之间")
    text = row["text"]
    if not text.strip():
        raise ValueError("空白台词")
    if re.search(r"\[(?:笑|清嗓子|叹气|咳嗽)\]", text):
        raise ValueError("请将动作标记移到表演计划中，以免重复发声")
    pauses = aligned_pauses(text, row.get("pauses", []))
    # Sub-180 ms phrasing is better expressed by prosody than a separate inference.
    hard = {k: v for k,v in pauses.items() if v >= .18 and 0 < k < len(text)}
    points = [0, *sorted(hard), len(text)]
    rhythmic = False
    if (adaptive and row["speaker"] != "narrator" and not row.get("manual_acting")
            and row.get("reason") != "保守基线" and not row.get("action")
            and (row.get("delivery") or row.get("intention"))):
        # A call boundary may change timbre, especially within a recorded
        # message. Leave those and short/explicitly staged turns intact.
        continuous = row.get("voice_scene", {}).get("channel") in ("playback","record")
        rhythmic = not continuous and len(text) >= 39 and len(points) == 2
        for a,b in zip(points, points[1:]):
            if continuous:
                continue
            for k, gap in _rhythm(text, a, b, row.get("emphasis", [])):
                if k not in pauses and not any(abs(k-off) < 4 for off in pauses):
                    hard[k] = gap
                    rhythmic = True
    points = [0, *sorted(hard), len(text)]
    for a,b in zip(points, points[1:]):
        hard.update(_auto_breaks(text, a, b, limit))
    hard[len(text)] = row["pause_after_s"]
    action = EVENTS.get(row.get("action"), "")
    offset = row.get("action_offset", 0)
    start = 0
    out = []
    for end in sorted(hard):
        piece = text[start:end]
        if not SPEECH.search(piece):
            raise ValueError("停顿产生了空白的子句")
        spoken = piece
        if action and (start <= offset < end or offset == end == len(text)):
            i = offset - start
            spoken = piece[:i] + action + piece[i:]
        notes = []
        for k,secs in pauses.items():
            if start < k < end:
                notes.append(f"在「{text[max(start,k-6):k]}」之后稍顿")
        instruction = _local_direction(row, piece, start, end, rhythmic)
        out.append(dict(start=start, end=end, text=piece, spoken=spoken,
                        instruction=instruction + "。".join(notes), pause=hard[end]))
        start = end
    if "".join(p["text"] for p in out) != text:
        raise RuntimeError("断句未完整覆盖原文")
    return out

