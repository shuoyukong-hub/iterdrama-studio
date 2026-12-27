"""Render a complete play through a single local Breeze server."""
from __future__ import annotations

import math
from pathlib import Path
import time

from dialogue.breeze import (Breeze, LOCAL_URL, RATE, atomic_write, canonical,
                             digest, wav_bytes, write_json)
from dialogue.file_lock import exclusive
from dialogue.breeze_mix import render_mix
from emotion_arc.breeze_direction import phrases
from emotion_arc.breeze_cast import NARRATOR, design_prompt, reference_line, match, profile
from dialogue.breeze_breath import smooth_breaths
from emotion_arc.voice_scene import analyze, apply_channel, scene_rows
from emotion_arc.performance_plan import build_performance_plan, validate_plan
from dialogue.breeze import Reference, read_json, load_reference
from .atts_bridge import SynthesisResult

from emotion_arc.breeze_acting import prepare_plan
from emotion_arc.turn_timing import apply_timing as space_turns


def resolve_cast(story, bank_path=None, voice_map=None, *, audit=None):
    """Use supplied WAVs, existing registry voices, or a stable design per role."""
    speakers = {s.speaker if s.type == "dialogue" else "narrator" for s in story.segments}
    choices = voice_map or {}
    chars = {c.name: c for c in story.characters}
    voices, refs, designs = {}, {}, {}
    if bank_path:
        path = Path(bank_path).expanduser().resolve()
        bank = read_json(path)
        if not isinstance(bank, dict):
            raise ValueError("音色表需要按角色名索引")
    elif choices:
        from .config import Config
        path = Path(Config().SPEAKER_REGISTRY_PATH)
        bank = read_json(path)["speaker_registry"]
    for role in sorted(speakers):
        actor = chars.get(role)
        if bank_path or role in choices:
            key = choices.get(role, role)
            if key not in bank:
                raise ValueError(f"缺少 {role} 的 Breeze 参考音色 {key}，请检查 --voices 或 --voice-map")
            item = bank[key]
            if audit is not None:
                state, note = match(actor, item)
                audit[role] = dict(status=state, note=note, expected=profile(actor), reference=profile(item))
            filename = item.get("audio") if bank_path else item.get("ref_audio")
            if not filename:
                raise ValueError(f"{role} 没有参考录音")
            src = (path.parent / filename).resolve()
            if bank_path and not src.is_relative_to(path.parent):
                raise ValueError("参考录音请放在音色表所在目录")
            if not src.is_file():
                raise ValueError(f"{role} 缺少参考录音 {src.name}")
            if item.get("sha256") and digest(src.read_bytes()) != item["sha256"]:
                raise ValueError(f"{role} 的参考音频已变更")
            ref = load_reference(src, item.get("text") or item.get("transcript") or "")
            if any(ref.data == old.data for old in refs.values()):
                raise ValueError(f"重复的角色参考音：{role}")
            refs[role] = ref
            voice = item.get("id") or key
        else:
            if role == "narrator":
                actor = NARRATOR
            style = design_prompt(actor)
            if audit is not None:
                audit[role] = dict(status="design", expected=profile(actor), instruction=style)
            designs[role] = style
            voice = "design-" + digest(canonical([role, style]))[:16]
        if not isinstance(voice, str) or not voice.strip() or voice in voices.values():
            raise ValueError(f"角色音色编号无效或重复：{role}")
        voices[role] = voice
    return voices, refs, designs


def _plan(story, voices, planning, scenes, *, supplied=None, arc=None, history=()):
    """Keep the provenance of an automatic direction separate from neutral or manual reads."""
    from emotion_arc.arc_predictor import EmotionArc, predict_emotion_arc
    from dialogue.Voice_Prompt import default_voice_model

    if supplied is not None:
        return validate_plan(story, voices, supplied), {"mode": "explicit"}, None, False
    if planning not in ("neutral", "contextual"):
        raise ValueError("请选择 neutral 或 contextual")
    if isinstance(arc, dict):
        arc = EmotionArc.from_dict(arc)
    contextual = planning == "contextual" or arc is not None
    if not contextual:
        meta = {"mode": "neutral"}
    elif arc is not None:
        meta = {"mode": "supplied_arc"}
    else:
        meta = {
            "mode": "contextual", "version": 1, "model": default_voice_model(),
            "story": digest(canonical(story.as_dict())),
            "voices": digest(canonical(voices)), "scenes": digest(canonical(scenes)),
        }
        for old in history:
            if not isinstance(old, dict) or old.get("backend") != "breeze" or old.get("planning") != meta:
                continue
            plan = old.get("performance_plan")
            arc_data = old.get("emotion_arc")
            if not isinstance(plan, list) or not isinstance(arc_data, dict):
                continue
            if old.get("plan_hash") != digest(canonical([plan, arc_data])):
                continue
            # A corrupt automatic cache is never treated as a hand-written plan.
            try:
                restored = EmotionArc.from_dict(arc_data)
                if len(restored.arc_points) < 3:
                    continue
                return validate_plan(story, voices, plan), meta, arc_data, True
            except (KeyError, IndexError, ValueError, TypeError, AttributeError):
                continue
        text = "\n".join(f"{s.speaker}：{s.text}" for s in story.segments)
        arc = predict_emotion_arc(text, story.title)
    plan = build_performance_plan(story, voices, contextual=contextual, arc=arc, voice_scenes=scenes)
    return validate_plan(story, voices, plan), meta, arc.as_dict() if arc is not None else None, False


def plan_for(story, voice_map, performance_plan=None, planning="neutral", arc=None, scenes=None):
    return _plan(story, voice_map, planning, scenes, supplied=performance_plan, arc=arc)[0]


def options_for(seg, row, overrides, pieces, role_seed, cfg):
    """Bind every override to the source segment ID and text, not a transient row number."""
    settings = overrides.get(seg.segment_id, {})
    if not isinstance(settings, dict):
        raise ValueError(f"重配设置需要 JSON 对象：{seg.segment_id}")
    if settings and (settings.get("text") != seg.text or settings.get("speaker") != row["speaker"]):
        raise ValueError(f"重配目标与正文不符：{seg.segment_id}")
    settings_keys = {"text", "speaker", "seed", "cfg", "gain_db", "parts", "note"}
    if set(settings) - settings_keys:
        raise ValueError(f"重配选项不受支持：{set(settings)-settings_keys}")
    updates = settings.get("parts", {})
    if set(updates) - {str(i+1) for i in range(len(pieces))}:
        raise ValueError("重配子句编号不存在")
    for p, piece in enumerate(pieces, 1):
        updates_p = updates.get(str(p), {})
        if set(updates_p) - {"instruction","seed","cfg","spoken","pause","gain_db"}:
            raise ValueError("无效的子句重配设置")
        piece.update(seed=settings.get("seed", role_seed), cfg=settings.get("cfg", cfg),
                     gain_db=settings.get("gain_db", 0))
        if "spoken" in updates_p and not str(settings.get("note") or "").strip():
            raise ValueError("读音替代需说明依据")
        piece.update(updates_p)
        if "pause" in updates_p:
            piece["pause_override"] = True
        for key in ("spoken", "instruction"):
            if not isinstance(piece[key], str) or not piece[key].strip():
                raise ValueError(f"配音正文与指令均不可为空：{seg.segment_id}.{p}")
        for key in ("cfg", "gain_db", "pause"):
            if type(piece[key]) not in (float, int) or not math.isfinite(piece[key]):
                raise ValueError(f"{key} 应是有限数字：{seg.segment_id}.{p}")
        if (type(piece["seed"]) is not int or not 0 <= piece["seed"] < 2**31
                or piece["cfg"] <= 0):
            raise ValueError(f"无效语音种子或 CFG：{seg.segment_id}.{p}")
        if not 0 <= piece["pause"] <= 2 or not -9 <= piece["gain_db"] <= 6:
            raise ValueError("停顿或音量超出范围")
    return pieces


def synthesize_story(story, *, bank_path=None, voice_map=None, output_path, performance_plan=None, emotion_arc=None,
                     planning="neutral", overrides=None, cache_dir=None,
                     base_url=LOCAL_URL, cfg=2., seed=42, resume=True, verbose=True,
                     turn_gap=None, narrator_gap=None,
                     scene_overrides=None, scene_expression=None, history=()):
    started = time.perf_counter()
    casting = {}
    voices, refs, designs = resolve_cast(story, bank_path, voice_map, audit=casting)
    if verbose:
        for role, info in casting.items():
            if info["status"] in ("conflict","unknown"):
                print(f"{role} · {info['note']}，沿用指定音色，建议复听", flush=True)
    if scene_expression is None:
        scene_expression = performance_plan is not None or planning != "neutral" or emotion_arc is not None
    scenes = analyze(scene_rows(story), scene_overrides, expressive=scene_expression)
    plan, provenance, arc_data, reused = _plan(
        story, voices, planning, scenes, supplied=performance_plan, arc=emotion_arc, history=history
    )
    if verbose:
        labels = {"explicit": "指定演绎计划", "neutral": "中性演绎", "supplied_arc": "指定情绪曲线",
                  "contextual": "复用全剧曲线与逐句计划" if reused else "新建全剧曲线与逐句计划"}
        print("演绎方式 · " + labels[provenance["mode"]], flush=True)
    plan = prepare_plan(plan, scenes, expressive=scene_expression)
    validate_plan(story, voices, plan)
    overrides = overrides or {}
    ids = [s.segment_id or f"s{i:04d}" for i, s in enumerate(story.segments, 1)]
    if len(set(ids)) != len(ids) or not all(ids) or set(overrides)-set(ids):
        raise ValueError("段号缺失、重复或重配表中含无效段号")
    output = Path(output_path).resolve()
    if output.suffix.lower() != ".wav":
        raise ValueError("输出路径需要以 .wav 结尾")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(".wav.manifest.json")
    cache = Path(cache_dir) if cache_dir else output.parent/".breeze-cache"
    cast_seeds = {role: (seed + int(digest(key.encode())[:6], 16)) % 2**31
                  for role, key in voices.items()}
    if not plan:
        raise ValueError("无法合成空剧本")
    if overrides and any(not seg.segment_id for seg in story.segments):
        raise ValueError("使用重配表时所有片段必须有稳定的 segment_id")
    queue = []
    for s, r in zip(story.segments, plan):
        # Indexed manual readings belong to the original cut points.
        setting = overrides.get(s.segment_id, {})
        anchored = isinstance(setting, dict) and bool(setting.get("parts"))
        pieces = phrases(r, adaptive=scene_expression and not anchored)
        queue.append(options_for(s, r, overrides, pieces, cast_seeds[r["speaker"]], cfg))
    space_turns(plan, queue, turn_gap=turn_gap, narrator_gap=narrator_gap)
    takes, records = [], []
    # Retain only recordings that will actually be played back. Explicit
    # recasting or a new reading requested for a replay takes precedence.
    needed = {r["replay_of"] for r in plan if "replay_of" in r}
    recorded = {}
    with (output.with_suffix(".wav.lock")).open("a+b") as lock:
        exclusive(lock)
        with Breeze(cache, base_url) as backend:
            backend.on_wait = print if verbose else None
            for name, instruction in designs.items():
                ref_text = reference_line(next((c for c in story.characters if c.name == name), None))
                _, receipt = backend.speak(ref_text, instruction, seed=cast_seeds[name], cfg=4, resume=resume)
                refs[name] = Reference.load(cache/(receipt["key"]+".wav"), ref_text)
            for i,(s,row,pieces) in enumerate(zip(story.segments, plan, queue), 1):
                role = row["speaker"]
                rec = dict(index=i, segment_id=ids[i-1], speaker=role, voice=voices[role],
                           text=s.text, parts=[])
                rec["voice_scene"] = row["voice_scene"]
                source_id = row.get("replay_of")
                source = recorded.get(source_id)
                opts = overrides.get(ids[i-1], {})
                if source and (len(source) != len(pieces) or any(
                        not set(update) <= {"gain_db", "pause"} for update in opts.get("parts", {}).values())
                        or any(k in opts and any(old[k] != opts[k] for _,old in source)
                               for k in ("seed","cfg"))):
                    source = None
                if ids[i-1] in needed:
                    recorded[ids[i-1]] = []
                for j,part in enumerate(pieces,1):
                    if verbose:
                        print(f"{i:02}/{len(plan)}.{j} {role} {part['text'][:15]}", flush=True)
                    if source:
                        x, original = source[j-1]
                        part = dict(part, **{k:original[k] for k in ("spoken","instruction","seed","cfg")})
                        receipt = dict(original["take"], replay_of=source_id)
                    else:
                        x, receipt = backend.speak(part["spoken"], part["instruction"],
                                    ref=refs[role], seed=part["seed"], cfg=part["cfg"], resume=resume)
                    adjustments = []
                    if source:
                        adjustments = original.get("breath_adjustments", [])
                    elif (scene_expression and row.get("reason") != "保守基线"
                          and "instruction" not in opts.get("parts", {}).get(str(j), {})):
                        x, adjustments = smooth_breaths(x, row)
                    part["breath_adjustments"] = adjustments
                    if ids[i-1] in needed:
                        recorded[ids[i-1]].append((x, dict(part, take=receipt)))
                    x = apply_channel(x, row["voice_scene"])
                    takes.append((x, role, part["pause"], part["gain_db"]))
                    rec["parts"].append({**part, "take":receipt, "part":j})
                records.append(rec)
        if len(records) != len(story.segments) or any(not r["parts"] for r in records):
            raise RuntimeError("不允许导出缺段的整剧")
        audio, timeline, mix = render_mix(takes)
        cursor = 0
        for rec in records:
            for part in rec["parts"]:
                part["timeline"] = timeline[cursor]
                cursor += 1
            rec["start"] = rec["parts"][0]["timeline"]["start"]
            rec["end"] = rec["parts"][-1]["timeline"]["end"]
        for left, right in zip(records, records[1:]):
            last = left["parts"][-1]
            samples = right["parts"][0]["timeline"]["active_start"] - last["timeline"]["active_end"]
            last["timing"]["actual_s"] = round(samples / RATE, 6)
        wav = wav_bytes(audio)
        stats = dict(mix=mix, model=backend.model, backend="breeze", casting=casting, wav_sha256=digest(wav),
                     turn_gap_s=turn_gap, narrator_gap_s=narrator_gap,
                     timing_policy="contextual" if turn_gap is None and narrator_gap is None else "configured",
                     render_seconds=round(time.perf_counter()-started,3),
                     story_sha256=digest(canonical(story.as_dict())))
        result = SynthesisResult(str(output), RATE, len(audio)/RATE, len(records), len(plan), [],
                                 voices, plan, eval_summary=stats, segment_records=records,
                                 manifest_path=str(manifest), performance_plan=plan)
        atomic_write(output, wav)
        write_json(manifest, {
            **result.as_dict(), "backend": "breeze", "eval_summary": stats,
            "voice_map": voices, "story": story.as_dict(), "overrides": overrides,
            "planning": provenance, "emotion_arc": arc_data, "reused_plan": reused,
            "plan_hash": digest(canonical([plan, arc_data])),
        })
    return result

