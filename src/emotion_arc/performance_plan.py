"""角色级演绎计划：剧情语义决定类别，确定性约束限制参数摆幅。"""
from __future__ import annotations

import json
import math

EMOTIONS = {"neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted"}
ACTIONS = {"", "sighs", "gasps", "laughs"}


def number(value, low, high, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{field} must be finite in [{low}, {high}]")
    return value


def scene_ids(story):
    result = [0] * len(story.segments)
    for n, scene in enumerate((story.story_core or {}).get("scenes", []), 1):
        start, end = scene.get("segment_start"), scene.get("segment_end")
        if not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end <= len(result):
            raise ValueError("Invalid scene range")
        for i in range(start - 1, end):
            result[i] = n
    return result


def _constrain(story, voices, raw, states=None, offset=0, voice_scenes=None, *, scenes=None):
    """Keep state per actor, even when other actors speak between their lines."""
    states = states if states is not None else {}
    scenes = scene_ids(story) if scenes is None else scenes
    plan = []
    for local, row in enumerate(raw):
        i = offset + local
        seg = story.segments[i]
        if type(row.get("index")) is not int or row.get("index") != i + 1:
            raise ValueError("Performance plan indices must exactly cover requested segments")
        speaker = seg.speaker if seg.type == "dialogue" else "narrator"
        emotion = row.get("emotion", "neutral")
        action = row.get("action", "")
        if emotion not in EMOTIONS or action not in ACTIONS:
            raise ValueError("Invalid emotion or performance action")
        intensity = number(row.get("intensity", .3), 0, 1, "intensity")
        speed = number(row.get("speed", 1), .5, 2, "speed")
        pause = number(row.get("pause_after_s", .25), 0, 2, "pause_after_s")
        reason = row.get("reason") if row.get("reason") is not None else ""
        event = row.get("event") if row.get("event") is not None else ""
        if not isinstance(reason, str) or not isinstance(event, str):
            raise ValueError("reason 和 event 请用文字，缺省时填空字符串")
        reason, event = reason.strip(), event.strip()
        from .acting import annotations
        acting = annotations({**row, "text": seg.text})
        evidence = row.get("event_evidence", [])
        if not isinstance(evidence, list):
            raise ValueError("event_evidence must be a list")
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError("event_evidence 每条都必须包含 index 与 quote")
            index, quote = item.get("index"), item.get("quote")
            if type(index) is not int or not 1 <= index <= i + 1 or not isinstance(quote, str) or not quote or quote not in story.segments[index-1].text:
                raise ValueError("事件证据必须引用当前或此前片段的原文")
        if action and not reason:
            raise ValueError("Performance actions require textual justification")
        scene = voice_scenes[i] if voice_scenes is not None else None
        playback = scene is not None and scene["channel"] == "playback"
        previous = states.get(speaker)
        reset = ""
        if scene is not None:
            old = (previous or {}).get("voice_scene", {})
            if playback:
                reset = "回放使用录制状态"
            elif previous and (previous["scene_id"] != scenes[i] or
                               old.get("timeline", {}).get("cut") != scene.get("timeline", {}).get("cut")):
                reset = "场景或时间切换"
            if reset:
                previous = None
        proposed = dict(emotion=emotion, intensity=intensity, speed=speed)
        if speaker == "narrator":
            emotion, intensity, speed, action = "neutral", .25, 1.0, ""
            acting = annotations({"text": seg.text, "delivery": "稳定中性旁白"})
        else:
            speed = max(.9, min(1.1, speed))
            if previous:
                speed = max(previous["speed"] - .04, min(previous["speed"] + .04, speed))
                # A textual event may justify a stronger transition; arbitrary category adjacency is not assumed.
                delta = .35 if event else .18
                intensity = max(previous["intensity"] - delta, min(previous["intensity"] + delta, intensity))
                if emotion != previous["emotion"] and not event:
                    emotion = previous["emotion"]
        row = {
            "index": i + 1, "scene_id": scenes[i], "type": seg.type,
            "speaker": speaker, "text": seg.text, "voice": voices[speaker],
            "emotion": emotion, "intensity": round(intensity, 3),
            "speed": round(speed, 3), "vol": 1.0, "pitch": 0,
            "pause_after_s": round(pause, 3), "action": action,
            "reason": reason, "event": event,
            "event_evidence": evidence, **acting,
        }
        if scene is not None:
            from .breeze_acting import prepare_line
            row = prepare_line(row, scene, expressive=True)
            row["state_audit"] = dict(proposed=proposed, reset=reset,
                                      previous=(previous or {}).get("index"))
        plan.append(row)
        if not playback:
            states[speaker] = row
    return plan


def _director_rows(content, requested, story, voices, voice_scenes, *, check_cues):
    """Check model output in isolation. State advances only with a full valid batch."""
    from .breeze_acting import missing_cues

    try:
        rows = json.loads(content)["segments"]
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("请返回一个带 segments 数组的完整 JSON 对象") from exc
    if not isinstance(rows, list) or len(rows) != len(requested):
        raise ValueError("演绎计划缺句或多句，请严格按 requested 逐项返回")
    if any(not isinstance(row, dict) or type(row.get("index")) is not int
           or row["index"] != index for row, index in zip(rows, requested)):
        raise ValueError("index 必须与 requested 中的原段号、顺序完全相同，不能重新编号")
    valid, errors = {}, {}
    scenes = scene_ids(story)
    for index, row in zip(requested, rows):
        try:
            _constrain(story, voices, [row], offset=index - 1, voice_scenes=voice_scenes, scenes=scenes)
            if check_cues and missing_cues([row], story, index - 1):
                raise ValueError("对白缺少具体的 intention 或 delivery")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "字段类型或结构错误，请核对数组、对象与数值"
            if reason.startswith("pause offsets"):
                length = len(story.segments[index - 1].text)
                internal = f"offset 须为 1 到 {length - 1} 的不重复整数" if length > 1 else "此句无内部位置，请填 []"
                reason = f"pauses 只记录句内停顿，{internal}。起句停顿写入 delivery，句尾用 pause_after_s"
            elif reason.startswith("emphasis must"):
                reason = "emphasis 必须逐字引用本句的连续短语，没有合适重音时填 []"
            elif reason.startswith("action_offset"):
                reason = "action_offset 不得超出原文长度，无动作填 0"
            elif reason.startswith("Invalid emotion"):
                reason = "emotion 或 action 超出规定枚举范围"
            errors[index] = "第 " + str(index) + " 段 " + reason[:150]
        else:
            valid[index] = row
    return valid, errors


def _director_request(payload, accepted, errors):
    """Retry only unresolved rows, preserving the script, arc and actor context."""
    pending = [i for i in payload["requested"] if i not in accepted]
    request = dict(payload, requested=pending)
    if "voice_scenes" in request:
        request["voice_scenes"] = [v for v in payload["voice_scenes"] if v["index"] in pending]
    if errors:
        # Other rows are proposals. Never treat later lines or a replay as a live state.
        speakers = {row["index"]: row["speaker"] for row in payload["context"]}
        scenes = {row["index"]: row for row in payload.get("voice_scenes", [])}
        def cut(index):
            return scenes.get(index, {}).get("timeline", {}).get("cut")
        prior = []
        for i, row in sorted(accepted.items()):
            if not pending or not 0 < pending[0] - i <= 2 or cut(i) != cut(pending[0]):
                continue
            channel = scenes.get(i, {}).get("channel", "live")
            if channel == "playback" or speakers[i] == "narrator":
                continue
            cue = {key: row[key] for key in ("index", "emotion", "intensity", "speed") if key in row}
            prior.append(dict(cue, speaker=speakers[i], channel=channel, relation="earlier"))
        request["correction"] = {
            "instruction": ("只返回 requested 中仍缺的片段，保持原段号和顺序。每段字段要完整。"
                            "previous_states 是整批开始时的状态。accepted_context 是已有的前文演法建议，仅供参考。"),
            "errors": errors, "accepted_context": prior,
        }
    return request


def build_performance_plan(story, voices, *, contextual=True, arc=None, client=None, model=None, voice_scenes=None):
    required = {seg.speaker if seg.type == "dialogue" else "narrator" for seg in story.segments}
    missing = sorted(required.difference(voices))
    if missing:
        raise ValueError("请先补齐以下角色的音色：" + "、".join(missing))
    if not contextual:
        raw = []
        if arc is not None:
            from .arc_driver import _find_bracket, RATE_TO_VALUE
        total, cumulative = sum(len(s.text) for s in story.segments) or 1, 0
        for i, seg in enumerate(story.segments):
            emotion, intensity, speed = "neutral", .3, 1.0
            if arc is not None:
                pos = (cumulative + len(seg.text) / 2) / total
                left, right, fraction = _find_bracket(pos, arc.arc_points)
                emotion = left.emotion if fraction < .5 else right.emotion
                intensity = left.intensity + (right.intensity - left.intensity) * fraction
                speed = RATE_TO_VALUE[left.speech_rate] + (RATE_TO_VALUE[right.speech_rate] - RATE_TO_VALUE[left.speech_rate]) * fraction
            raw.append(dict(index=i+1, emotion=emotion, intensity=intensity, speed=speed,
                            event="", reason="保守基线" if arc is None else "全局弧线建议；无角色事件证据时保留上次情绪"))
            cumulative += len(seg.text)
        return _constrain(story, voices, raw, voice_scenes=voice_scenes)

    from dialogue.Voice_Prompt import llm_chat, load_model_and_tokenizer
    if client is None:
        client, tokenizer = load_model_and_tokenizer()
    else:
        tokenizer = None
    system = """你是有声剧配音导演。只输出 JSON 对象 {"segments":[...]}。
为 requested 中每个片段按原序输出 index, emotion, intensity(0~1), speed(0.9~1.1),
pause_after_s(0~1.2), action(""/sighs/gasps/laughs), reason, event。
另输出 intention(说话目的)、delivery(具体表演方式，不能要求换音色)、emphasis(原文重音短语数组)，
pauses 只记录句内停顿，数组元素为 {"offset":2,"seconds":0.2}。offset 为从原文开头数过的字符数，
含标点，必须大于 0、小于本句字符数且互不重复。seconds 范围 0.01~1.2。
句首犹豫写在 delivery，句尾停顿写 pause_after_s；不确定准确位置就填 pauses:[]。
action_offset(动作插入原文的字符下标，0=句前，文字长度=句尾)，
event_evidence([{index:触发片段编号,quote:该片段的原文摘录}])。
事件依据只能来自当前或之前片段，不可引用未来发生的事。没有依据时 event 和 event_evidence 都为空。
不要每句都停顿或添加动作；重音最多两处。旁白不添加句内动作与特殊表演。
emotion 仅 neutral/happy/sad/angry/surprised/fearful/disgusted。
结合人物性格、所知信息、当前目标、对方台词和 previous_states，判断每个人自己的情绪。
情绪变化必须给出 event（引用触发变化的台词或事件）；无变化时 event 为空。
愤怒可以低声克制，悲伤不必哭泣；保留潜台词，不把全场氛围套给所有角色。
旁白 neutral、speed=1、action 为空。表演动作默认空，只有文本明确支持时才使用并在 reason 解释。
停顿考虑犹豫、思考、打断、回应和句尾标点；不为每个换人自动加长停顿。
不要改写文本、角色、音色，也不要为了情绪丰富而轮流使用标签。
示例：{"segments":[{"index":1,"emotion":"neutral","intensity":0.3,"speed":1.0,"pause_after_s":0.25,"action":"","reason":"平静询问","event":""}]}"""
    if voice_scenes is not None:
        from .breeze_acting import prepare_plan
        if len(voice_scenes) != len(story.segments):
            raise ValueError("场景分析与当前剧本不匹配")
        system = system.split("示例：")[0] + """
每句对白必须给出非空的 intention 和 delivery。只写可以实际发声的动作，说明起音、重读或句尾如何变化。
emphasis 只引用原文，不强行为短应答加重音。速度只写入 speed，语气与主情绪必须相容。
普通对白用清晰的日常发声。低落不等于耳语，紧张不等于喘气，只有剧本支持时才安排明显吸气、哭腔、叹息。
长句按意图转折分层，在原文重音、问答和让步处表现变化，避免每个分句都用同样的起音和尾调。
capture_mode 为 incidental 表示现场声音被同步收录，按当时的对象和动作说话，不要自动演成录制留言。
同一人的跨场、跨时间台词独立判断。回放只表达录制当时说话人的意图，不继承收听时的心情，
也不更新此人当前状态。引用前文录制段时保持原意。不能推断录制时间就不要编造。
例：{"segments":[{"index":1,"emotion":"neutral","intensity":0.4,"speed":1,
"pause_after_s":0.3,"action":"","reason":"向对方确认","event":"","event_evidence":[],
"intention":"询问能否改期","delivery":"犹豫后开口，句尾轻抬","emphasis":[],"pauses":[],"action_offset":0}]}"""
    plan, states = [], {}
    # Bounded requests with nearby context and explicit persistent actor state.
    for start in range(0, len(story.segments), 20):
        end = min(start + 20, len(story.segments))
        payload = {
            "title": story.title, "story_core": story.story_core,
            "characters": story.as_dict()["characters"],
            "previous_states": states,
            "context": [dict(index=i+1, type=s.type, speaker=s.speaker, text=s.text)
                        for i, s in enumerate(story.segments) if max(0,start-4) <= i < min(end+4,len(story.segments))],
            "requested": list(range(start+1,end+1)),
            "global_arc": arc.as_dict() if arc is not None else None,
        }
        if voice_scenes is not None:
            # Only live states belonging to the opening scene enter this batch.
            active_scene = scene_ids(story)[start]
            def cut(sc):
                return sc.get("timeline", {}).get("cut")
            payload["previous_states"] = {
                name: {k:r[k] for k in ("index","emotion","intensity","speed","speaker")}
                for name,r in states.items() if name != "narrator" and r["scene_id"] == active_scene
                and cut(r["voice_scene"]) == cut(voice_scenes[start])}
            payload["voice_scenes"] = [
                dict(index=i+1, **{k:voice_scenes[i][k]
                                  for k in ("place","channel","distance","state","timeline","capture_mode") if k in voice_scenes[i]})
                for i in range(start,end)]
            payload["staging"] = ("按场所、发声媒介、距离和身体状态调整表演。record 是现场录制，"
                                  "playback 是回放先前的声音。音效另行处理，不得念出指令、增加台词或改变身份。"
                                  "发声方式不能替代人物的知情边界。")
        accepted, errors = {}, []
        last_error = None
        for attempt in range(3):
            request = _director_request(payload, accepted, errors)
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(request, ensure_ascii=False)}]
            model_options = {"model_name": model} if model else {}
            try:
                _, content = llm_chat(client, tokenizer, messages, max_new_tokens=8192,
                                      enable_thinking=False, temperature=.3, json_mode=True, **model_options)
                valid, rejected = _director_rows(
                    content, request["requested"], story, voices, voice_scenes,
                    check_cues=voice_scenes is not None and attempt == 0,
                )
            except (ValueError, KeyError, TypeError) as exc:
                last_error = exc
                errors = [str(exc)[:160] if isinstance(exc, ValueError) else "模型返回字段缺失或格式错误"]
                continue
            last_error = None
            accepted.update(valid)
            errors = list(rejected.values())
            if not errors:
                break
        if errors:
            raise ValueError(f"角色演绎计划生成失败（第 {start+1}–{end} 段），{errors[0]}。未开始语音合成") from last_error
        # Apply chronological constraints only once. A failed attempt must never
        # advance the actor or turn a playback into a new live event.
        rows = [accepted[i] for i in payload["requested"]]
        next_states = dict(states)
        batch = _constrain(story, voices, rows, next_states, start, voice_scenes)
        states = next_states
        plan.extend(batch)
    return prepare_plan(plan, voice_scenes) if voice_scenes is not None else plan


def validate_plan(story, voices, plan):
    if not isinstance(plan, list) or len(plan) != len(story.segments):
        raise ValueError("演绎计划必须覆盖全部片段")
    scenes = scene_ids(story)
    for i, (seg, row) in enumerate(zip(story.segments, plan), 1):
        speaker = seg.speaker if seg.type == "dialogue" else "narrator"
        for key, value in {"index":i,"scene_id":scenes[i-1],"speaker":speaker,"type":seg.type,"text":seg.text,"voice":voices[speaker]}.items():
            if row.get(key) != value:
                raise ValueError(f"演绎计划第 {i} 句 {key} 与当前剧本/音色不匹配")
        if row.get("emotion") not in EMOTIONS or row.get("action", "") not in ACTIONS:
            raise ValueError("Invalid performance enum")
        from .acting import annotations
        annotations(row)
        evidence = row.get("event_evidence", [])
        if not isinstance(evidence, list) or not all(isinstance(v, dict) for v in evidence):
            raise ValueError(f"演绎计划第 {i} 句事件证据格式错误")
        for item in evidence:
            index, quote = item.get("index"), item.get("quote")
            if type(index) is not int or not 1 <= index <= i or not isinstance(quote, str) or not quote or quote not in story.segments[index-1].text:
                raise ValueError("演绎计划事件证据与剧本不匹配")
        number(row["intensity"],0,1,"intensity")
        number(row["speed"],.9,1.1,"speed")
        number(row["pause_after_s"],0,2,"pause_after_s")
        if row.get("vol") != 1.0 or row.get("pitch") != 0:
            raise ValueError("计划必须保持固定音量和音高")
        if row.get("action") and not (isinstance(row.get("reason"), str) and row["reason"].strip()):
            raise ValueError("表演动作缺少依据")
        if speaker == "narrator" and (row["emotion"] != "neutral" or row["speed"] != 1 or row.get("action")):
            raise ValueError("旁白必须使用稳定基线")
    return plan
