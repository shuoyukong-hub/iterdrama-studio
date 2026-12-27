"""Speaker-bound, causal cues for Breeze. No network or story mutation."""
from __future__ import annotations

import re
from collections.abc import Mapping

CHANNELS = {
    "live": "",
    "record": "本人正在近距离录制留言，现场原声，面向收听的人说话",
    "playback": "听到的是已经录好的留言从小扬声器播放，保留原说话人的音色",
    "phone": "电话另一端的人声，有听筒传来的距离感，咬字清楚",
    "radio": "通过广播扬声器传来，投射清楚，保留人物本来的声音",
    "intercom": "对讲机另一端的短距离通话，简洁清楚",
}
DISTANCES = {
    "normal": "", "close": "贴近听者说话，声音轻而清晰",
    "far": "隔着一段距离朝对方送声，避免尖叫",
    "door": "隔着关上的门向另一侧说话",
}
STATES = {
    "plain": "", "hushed": "压低声音，保持每个字可辨",
    "breathless": "气息急促，句中稍换气，不吞字",
    "shaky": "声线微微发颤，努力稳住气息",
    "smiling": "话音中带一点笑意，不另加笑声",
    "holding_tears": "忍住哭腔，气息轻微收紧，避免嚎哭",
    "project": "朝对方扬声说，注意收住音量",
}
FIELDS = {"channel": CHANNELS, "distance": DISTANCES, "state": STATES}
DEFAULT = dict(channel="live", distance="normal", state="plain")
ROOMS = {
    "排练厅": "排练厅|排练室|音乐教室", "办公室": "办公室|办公桌",
    "茶水间": "茶水间", "后台": "戏台后台|后台木箱|戏服间",
    "通信室": "通信室|监控屏前", "室内": "卧室|床边|客厅|沙发里|厨房里",
    "户外": "农具园里|在梨园|树洞里|院子里|路边|广场上",
}
CUES = (
    ("channel", "playback", r"(?:录音笔|扬声器|播放器|手机|听筒|音箱)(?:里|中|内)?(?:传来|传出|响起|放出|播出).{0,12}(?:留言|录音|声音|嗓音|嗓门|话音)|(?:播放|回放|放出)(?:了|出)?(?:一段|这段|那段)?(?:留言|录音|语音)|(?:点开|按下播放键|按下回放键).{0,16}声音响了起来"),
    ("channel", "record", r"按住(?:了)?(?:语音键|录音键)|对着录音笔(?:说|开口)|开始录制留言"),
    ("channel", "phone", r"在电话里说|电话那(?:头|端)|听筒里传来|从电话里传来"),
    ("channel", "radio", r"广播(?:里|中)(?:传来|响起)|透过扩音器|通过广播说"),
    ("channel", "intercom", r"对讲机(?:里|中)(?:传来|响起)|从对讲机里"),
    ("distance", "door", r"隔着(?:一扇|关上的)?门(?:喊|问|说|答|叫|开口)"),
    ("distance", "close", r"凑到.{0,8}耳边|贴在.{0,6}耳边|附耳"),
    ("distance", "far", r"从远处(?:喊|传来|应)|隔着.{1,5}(?:喊|叫)"),
    ("state", "hushed", r"压低(?:了)?声音|低声(?:说|问|回答|道)|小声(?:说|问|道)"),
    ("state", "shaky", r"声音(?:有点|微微|开始)?(?:颤抖|发颤|抖|发抖)"),
    ("state", "breathless", r"气喘吁吁|上气不接下气|喘着粗气"),
    ("state", "smiling", r"笑着(?:说|问|答)|含笑(?:道|说)"),
    ("state", "holding_tears", r"强忍(?:着)?泪|哽咽着|忍住哭腔"),
    ("state", "project", r"高声(?:喊|道|说)|大声(?:喊|叫)"),
)
NEGATED = re.compile(r"(?:不曾|没(?:有)?|并未|还未|没有再|不会|别|尚未|准备|打算|想要|要不要|禁止|停止|关掉|如果|假如|不是|未|没能|无法|忘记|忘了|正要|差点).{0,5}$")


# A recorder can already be running when a different person speaks. Only
# narrated device actions count. Dialogue, intentions and quotations never
# open a take. Captured live speech keeps its in-room delivery.
DEVICE = re.compile(
    r"(?P<start>(?:按下|按了|摁下|摁了|按亮|按住)(?:了)?(?:录音笔(?:上|的|上面)?的?)?(?:红色的?|红)?录音键"
    r"|(?:录音笔|录音机|手机)(?:的|上|上的)?(?:那[个颗盏]小?|小)?(?:红点|红灯|录音灯)(?:也|还|仍然?|一直|依然|重新|又|已经|正){0,3}亮(?:了|着|起来)?"
    r"|(?:录音笔|录音机)(?:还|仍然?|一直|依然)?(?:开着|在录(?:音)?|没(?:有)?(?:关|停))"
    r"|录音(?:还在继续|一直没停|仍在继续|没有停下|开始了))"
    r"|(?P<stop>(?:按停|按下(?:了)?停止键|摁下(?:了)?停止键|关掉(?:了)?录音笔|关了录音笔|停止(?:了)?录音|停下(?:了)?录音"
    r"|录音(?:笔|机)(?:的|上|上的)?(?:红点|红灯|录音灯)(?:随即)?(?:熄灭|灭了|暗了)|录音结束"
    r"|(?:按下|按|摁下|点|点开|打开)(?:了)?(?:录音笔的?)?(?:回放|播放键)|(?:回放|播放)(?:了)?(?:刚才的?|刚录的?|这段|那段)?录音"
    r"|录音(?:笔|机)(?:里|中|内)?(?:传出|传来|放出|响起|播出)))")
DEVICE_NEGATED = re.compile(
    r"(?:没(?:有|能|来得及)?|别|不曾|并未|尚未|未曾|忘(?:了|记|记了)|准备|打算|将要|正要|想(?:要)?|试图|要不要|如果|假如|差点(?:儿)?|不肯|不敢|不能|不打算|还在等)[^，。！？；、\n]{0,7}$")
SPOKEN = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"')


def _capture(context, sid, active):
    line = SPOKEN.sub(" ", context)
    if CUT.search(line.strip()):
        active = None
    for clause in re.split(r"[，。！？；\n]", line):
        for action in DEVICE.finditer(clause):
            if DEVICE_NEGATED.search(clause[:action.start()]):
                continue
            if action.lastgroup == "start":
                active = dict(segment_id=sid, quote=action[0], field="channel")
            else:
                active = None
    return active


def scene_rows(story):
    return [dict(speaker=s.speaker if s.type == "dialogue" else "narrator",
                 text=s.text, segment_id=s.segment_id or f"s{i:04d}")
            for i, s in enumerate(story.segments, 1)]


def analyze(rows, overrides=None, *, expressive=True):
    """A direct voice cue lasts one turn. Recording can persist until a stop or cut.
    A room is context for the director, never a command to generate room noise.
    """
    overrides = {} if overrides is None else overrides
    ids = [r.get("segment_id") or f"s{i:04d}" for i, r in enumerate(rows, 1)]
    if (len(set(ids)) != len(ids) or not isinstance(overrides, Mapping)
            or set(overrides).difference(ids)):
        raise ValueError("场景表含重复或无效段号")
    roles = sorted({r["speaker"] for r in rows} - {"narrator"}, key=lambda x: (-len(x),x))
    person = re.compile("|".join(map(re.escape, roles))) if roles else None
    result = []
    room, place_at = "", None
    prior_places = {}
    capture = None
    for i, row in enumerate(rows):
        name, sid = row["speaker"], ids[i]
        scene = dict(**DEFAULT, evidence=[], segment_id=sid)
        if name == "narrator":
            context = re.sub("“[^”]*”|「[^」]*」", "", row["text"])
            capture = _capture(row["text"], sid, capture)
            # A time-zone cut can move the listener back to another location.
            # Resolve only explicit headings and places already seen there.
            head = re.match(r"^(家乡|老家|基地|本地|当地|北京|上海|澳门|香港|纽约|伦敦)时间", context)
            if head:
                room, place_at = prior_places.get(head[1], (head[1], sid))
            elif re.search(r"翌日|转场|次日|第二天|离开|过了一周|镜头转到", context):
                room, place_at = "", None
            for place, pattern in ROOMS.items():
                matches = re.finditer(pattern, context)
                if any(not re.search(r"(离开|走出|离开了|走出了)$",context[:m.start()])
                       for m in matches):
                    room, place_at = place, sid
                    break
            if head and room:
                prior_places[head[1]] = (room, place_at)
        elif i and rows[i-1]["speaker"] == "narrator":
            raw = rows[i-1]["text"]
            for clause in re.split(r"[。！？；\n]", re.sub("“[^”]*”|「[^」]*」", "", raw)):
                if re.search(r"[「“]|没(?:有)?听见|没有响起|并未响起|没响|还没播放",clause):
                    continue
                for field, value, pattern in CUES:
                    m = re.search(pattern,clause)
                    if not m or NEGATED.search(clause[:m.start()]):
                        continue
                    # A named actor wins over an unrelated listener or the next turn.
                    owners = list(person.finditer(clause[:m.start()])) if person else []
                    if field == "channel" and value in {"playback","phone","intercom","radio"}:
                        reported = [r for r in roles if r+"的声音" in clause or r+"的留言" in clause]
                        if reported:
                            owners = []
                            if name not in reported:
                                continue
                    if owners and owners[0][0] != name:
                        continue
                    if not owners and field != "channel" and not re.match(r"^(他|她|对方|说话人|声音)",clause):
                        continue
                    scene[field] = value
                    scene["evidence"].append(dict(segment_id=ids[i-1], quote=clause, field=field))
        if name != "narrator" and capture and scene["channel"] == "live":
            scene.update(channel="record", capture_mode="incidental")
            scene["evidence"].append(capture.copy())
        scene.update(place=room, place_at=place_at)
        if sid in overrides:
            rule = overrides[sid]
            if (not isinstance(rule, Mapping) or name=="narrator"
                    or not row.get("segment_id") or rule.get("speaker")!=name
                    or rule.get("text")!=row["text"] or not str(rule.get("reason") or "").strip()
                    or set(rule)-set(FIELDS)-{"text","speaker","reason","source","quote","recording_id"}
                    or not set(rule).intersection(FIELDS)):
                raise ValueError(f"场景修订与角色或原文不符：{sid}")
            origin = rule.get("source")
            quote = rule.get("quote")
            if (origin not in ids[:i+1] or not isinstance(quote,str) or not quote.strip()
                    or quote not in rows[ids.index(origin)]["text"]):
                raise ValueError(f"场景修订缺少可核对的前文：{sid}")
            for f, allowed in FIELDS.items():
                if f in rule:
                    if not isinstance(rule[f],str) or rule[f] not in allowed:
                        raise ValueError(f"不支持的场景参数：{f}")
                    scene[f] = rule[f]
            if "channel" in rule:
                scene.pop("capture_mode", None)
            if "recording_id" in rule:
                scene["recording_id"] = rule["recording_id"]
            scene["override"] = dict(source=origin, quote=quote, reason=rule["reason"])
        if not expressive:
            scene["state"] = "plain"
        result.append(scene)
    return bind_timeline(rows, result)


# Historical speech is a different performance from the listener's present.
# Keep textual anchors rather than inferring wall-clock times from a recording.
CUT = re.compile(r"^(?:翌日|次日|第二天|多年后|过了一周|转场|镜头转到|回到现实|"
                 r"(?:家乡|老家|基地|本地|当地|北京|上海|澳门|香港|纽约|伦敦)时间)")
CLOCK = re.compile(r"(?:上午|下午|凌晨|晚上|清晨)?[零一二两三四五六七八九十\d]{1,3}"
                   r"(?:点(?:半|[零一二三四五六七八九十\d]{1,3}分)?|[:：]\d{2})")


def _clock_stamp(text):
    """Bare 一点 is often an amount or a comparative, not a wall clock."""
    for match in CLOCK.finditer(text):
        if match[0] == "一点":
            prefix = text[max(0, match.start() - 12):match.start()]
            suffix = text[match.end():match.end() + 6]
            if not (re.search(r"(?:正午|中午|深夜|午夜|夜里|午后|时间|时刻|现在是|时针指向|钟指着|已是|已到|约在|定在)$", prefix)
                    or re.match(r"(?:钟|整|过后|刚过|一刻|三刻|[零一二两三四五六七八九十0-9]{1,3}分)", suffix)):
                continue
        return match
    return None


def bind_timeline(rows, scenes):
    """Link exact replays to a unique earlier take. Never borrow a later turn."""
    if len(rows) != len(scenes):
        raise ValueError("场景与原稿长度不一致")
    records, by_id, origins = {}, {}, {}
    cut, clock = None, None
    for row, sc in zip(rows, scenes):
        sid, role = sc["segment_id"], row["speaker"]
        if role == "narrator":
            line = re.sub("“[^”]*”|「[^」]*」", "", row["text"]).strip()
            if CUT.search(line):
                cut, clock = sid, None
            stamp = _clock_stamp(line)
            if stamp:
                clock = dict(segment_id=sid, quote=stamp[0])
        frame = dict(speaker=role, listener_place=sc["place"], cut=cut,
                     heard_at=sid, time_cue=clock)
        key = (role, row["text"].strip())
        sc.pop("playback_device", None)
        if sc["channel"] == "playback":
            evidence = [e.get("quote", "") for e in sc.get("evidence", []) if e.get("field") == "channel"]
            if sc.get("override"):
                evidence.append(sc["override"].get("quote", ""))
            if any("录音笔" in quote for quote in evidence):
                sc["playback_device"] = "recorder"
            link = sc.get("recording_id")
            if "recording_id" in sc:
                if not isinstance(link, str) or by_id.get(link) != key:
                    raise ValueError(f"回放须绑定前文同角色同台词的录制段：{sid}")
            elif len(records.get(key, [])) == 1:
                link = records[key][0]
            # An unlinked recording may predate the start of the story.
            frame.update(recorded_at=link, source="linked" if link else "unknown",
                         record_context=origins.get(link))
            # The speaker may state a time in an otherwise unlinked message.
            # Keep this separate from the playback clock. Do not infer its date.
            stated = re.search(r"(?:现在|此刻|我这边是?)\s*(" + CLOCK.pattern + r")", row["text"])
            if stated:
                frame["speaker_time_quote"] = stated[1]
        elif "recording_id" in sc:
            raise ValueError(f"仅回放可以指定录制来源：{sid}")
        elif sc["channel"] == "record":
            frame.update(recorded_at=sid, source="record")
            records.setdefault(key, []).append(sid)
            by_id[sid] = key
            origins[sid] = dict(place=sc["place"], time_cue=clock, segment_id=sid)
        sc["timeline"] = frame
    return scenes


def cues(scene):
    return [f[scene[k]] for k,f in FIELDS.items() if scene[k]!=DEFAULT[k]
            and not (k == "channel" and scene.get("capture_mode") == "incidental")]


def apply_channel(x, scene, rate=24000):
    """Postprocess one dry take, before measuring or matching levels. Never alter time."""
    import numpy as np
    from scipy.signal import butter, sosfilt
    mode = scene["channel"]
    bands = {"playback":(340,4000), "phone":(300,3450),
             "radio":(200,5400), "intercom":(400,3100)}
    pocket = mode == "playback" and scene.get("playback_device") == "recorder"
    if pocket:
        # A small recorder is less full and slightly quieter than the live actor.
        # Derive it from the same take with no timing change or extra effects.
        bands["playback"] = (430, 3380)
    y = x
    if mode in bands:
        y = sosfilt(butter(5,bands[mode], btype="bandpass",fs=rate,output="sos"),y)
    if scene["distance"]=="door":
        y = sosfilt(butter(2,2400,fs=rate,output="sos"),y)
    if y is x:
        return x
    # Partial dry signal keeps names, initials and consonants intelligible.
    y = .94*y + .06*x if pocket else .92*y + .08*x
    scale = min(3.,np.linalg.norm(x)/max(np.linalg.norm(y),1e-9),
                .94/max(np.max(np.abs(y)),1e-9))
    if pocket:
        scale *= 10 ** (-2 / 20)
    return np.asarray(y*scale,dtype=np.float32)
