"""Offline IndexTTS2 post-synthesis review shared by the desktop and the lab CLI."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf
from local_speech import transcribe, validate_review
from studio_data import ASSETS, cached_clip, digest, read, save

from dialogue import speech_review as review
from dialogue.doubao_tts import checked_audio, join_segments, write_wav

RATE = review.RATE


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def synthesize(local, jobs, progress):
    """One inference session per pass. Never use an archived experiment clip."""
    pending = {}
    for folder, request in jobs:
        cache = folder / "cache"
        cache.mkdir(exist_ok=True, parents=True)
        path = cache / (digest(request) + ".wav")
        if not valid(path, request):
            pending[path] = request
    if not pending:
        return
    paths = list(pending)

    def publish(i, samples):
        path = paths[i]
        audio = checked_audio(samples, RATE)
        checksum = write_wav(path, audio)
        save(
            path.with_suffix(".json"),
            {
                "status": "已完成",
                "sha256": checksum,
                "samples": len(audio),
                "synthesized_at": now(),
                "request": pending[path],
            },
        )

    local.infer(list(pending.values()), publish, progress)
    if not all(valid(p, req) for p, req in pending.items()):
        raise RuntimeError("本地合成缓存未通过完整性校验，可继续合成缺失片段")


def valid(path, request):
    return (
        cached_clip(path) and read(path.with_suffix(".json")).get("request") == request
    )


def clip(folder, key):
    path = folder / "cache" / (key + ".wav")
    if not cached_clip(path):
        raise ValueError("片段缓存已失效，请重新合成")
    return checked_audio(*sf.read(path, dtype="float32"))


def _playback(folder, request, source, progress):
    """Filter the selected PCM once. Both its key and actual bytes identify the take."""
    import run_receipts
    from emotion_arc.voice_scene import apply_channel

    link = request["replay"]
    key = source["key"]
    path = folder / "cache" / (key + ".wav")
    if not cached_clip(path):
        raise ValueError(f"第 {link['source_index']} 段原始录音已失效，请重新合成")
    checksum = read(path.with_suffix(".json"))["sha256"]
    if source.get("sha256", checksum) != checksum:
        raise ValueError("回放所依赖的录音已改变，请重新合成")
    derived = dict(request, replay=dict(link, source=key, source_sha256=checksum))
    target = digest(derived)
    dest = path.parent / (target + ".wav")
    cached = valid(dest, derived)
    if not cached:
        scene = request["performance"]["voice_scene"]
        wave = checked_audio(apply_channel(clip(folder, key), scene, RATE), RATE)
        save(dest.with_suffix(".json"), dict(
            status="已完成", request=derived, samples=len(wave),
            sha256=write_wav(dest, wave), synthesized_at=now(),
        ))
        progress(f"录音回放 · 沿用第 {link['source_index']} 段的实际录音")
    result = dict(key=target, sha256=read(dest.with_suffix(".json"))["sha256"],
                  source_key=key, source_sha256=checksum)
    run_receipts.write("replay", source=key, target=target, source_sha256=checksum,
                       sha256=result["sha256"], cached=cached)
    return derived, result


def prepare_replays(local, folder, requests, progress, *, force=False):
    """Resolve a preview or an unreviewed master without synthesizing a second read."""
    for index, request in requests.items():
        link = request.get("replay")
        if not link:
            continue
        if force:
            raise ValueError(f"回放跟随第 {link['source_index']} 段，请重配原录音")
        original = local.recordings[link["source"]]
        synthesize(local, [(folder, original)], progress)
        requests[index], _ = _playback(folder, request, {"key": link["source"]}, progress)


def mix(folder, plan, keys, backend):
    """Use the production fades and pauses. Index the exact sample boundaries."""
    import pyloudnorm as pyln

    parts = [clip(folder, key) for key in keys]
    if not parts or len(plan) != len(parts):
        raise ValueError("质检片段与剧本段数不符")
    records = [{"key": k, "samples": len(y)} for k, y in zip(keys, parts)]
    if backend == "breeze":
        from emotion_arc.turn_timing import desktop_mix_plan
        plan = desktop_mix_plan(plan, records)
    combined = join_segments(parts, plan, records)
    for y in parts:
        active = np.flatnonzero(np.abs(y) > 0.001)
        if active.size == 0:
            raise ValueError("检测到无有效语音的片段")
    pos = 0
    starts = []
    for i, row in enumerate(records):
        starts.append(round(pos * 1000 / RATE))
        row.update(start_sample=pos, end_sample=pos + row["samples"])
        pos += row["samples"] + row["inserted_samples"]
    if pos != len(combined):
        raise ValueError("音频拼接时长与片段索引不符")
    peak = float(np.max(np.abs(combined)))
    gain = min(1.0, 0.97 / peak)
    if pos > RATE // 2:
        loud = pyln.Meter(RATE).integrated_loudness(combined)
        if np.isfinite(loud):
            gain = min(10 ** ((-23.0 - loud) / 20.0), 0.97 / peak)
    combined *= gain
    name = digest([records, sha256(combined.tobytes()).hexdigest()]) + ".wav"
    checksum = write_wav(folder / name, combined)
    return {
        "file": name,
        "sha256": checksum,
        "duration": pos / RATE,
        "starts": starts,
        "records": records,
        "backend": backend,
        "gain": float(gain),
    }


def asr_signature(cfg):
    root = Path(cfg["asr_model_dir"]).resolve()
    files = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and not any(
            x.startswith(".") for x in f.relative_to(root).parts
        ):
            stat = f.stat()
            files.append((str(f.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    runner = sha256((ASSETS / "recognize_runner.py").read_bytes()).hexdigest()
    return digest([str(root), files, cfg["asr_python"], runner])


def inspect_batch(local, signature, targets, progress):
    """Reuse recognition only for the identical audio under the same ASR settings."""
    queue = {}
    analyses = {}
    for folder, key, line, result in targets:
        path = folder / "cache" / (key + ".wav")
        if not cached_clip(path):
            raise ValueError("质检前音频校验失败")
        meta = read(path.with_suffix(".json"))
        checksum = meta["sha256"]
        memo = path.parent / ("asr-" + digest([signature, checksum]) + ".json")
        result.update(key=key, sha256=checksum)
        if checksum not in analyses:
            analyses[checksum] = review.acoustics(clip(folder, key))
        response = None
        if memo.is_file():
            try:
                data = read(memo)
                body = data["body"]
                if (
                    digest(body) == data["hash"]
                    and body["sha256"] == checksum
                    and body["asr"] == signature
                    and isinstance(body["response"]["text"], str)
                    and body["response"]["text"].strip()
                ):
                    response = body["response"]
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if response is None:
            queue.setdefault(path, []).append((line, result, memo))
        else:
            result["evidence"] = review.evidence(line, response, analyses[checksum])

    paths = list(queue)

    def publish(i, response):
        if not isinstance(response, dict) or not isinstance(response.get("text"), str):
            raise ValueError("本地转写没有返回有效记录")  # noqa: TRY004 - invalid external data
        for line, result, memo in queue[paths[i]]:
            checksum = result["sha256"]
            result["evidence"] = review.evidence(line, response, analyses[checksum])
            if response["text"].strip():
                body = {"sha256": checksum, "asr": signature, "response": response}
                save(memo, {"hash": digest(body), "body": body})

    transcribe(local.cfg, local.bank.root.parent, paths, publish, progress)


def assemble(folder, requests):
    keys = [digest(req) for req in requests]
    if len(keys) == 1:
        return keys[0]
    if len(keys) != 2:
        raise ValueError("单句最多分成两部分")
    cache = folder / "cache"
    parts = [clip(folder, k) for k in keys]
    join = {
        "version": review.VERSION,
        "keys": keys,
        "pause": 0.22,
        "checksums": [read(cache / (k + ".json"))["sha256"] for k in keys],
    }
    key = digest(join)
    path = cache / (key + ".wav")
    if not valid(path, join):
        info = [{}, {}]
        y = join_segments(
            parts, [{"scene_id": 0, "pause_after_s": join["pause"]}] * 2, info
        )
        checksum = write_wav(path, checked_audio(y, RATE))
        save(
            path.with_suffix(".json"),
            {
                "status": "已完成",
                "sha256": checksum,
                "samples": len(y),
                "request": join,
                "parts": info,
                "synthesized_at": now(),
            },
        )
    return key


def options(p):
    settings = p.get("speech_options", {})
    if not isinstance(settings, dict):
        raise ValueError("作品发音表配置无效")  # noqa: TRY004 - invalid external data
    opts = {
        "glossary": settings.get("glossary", ""),
        "infer": settings.get("infer", True) is True,
    }
    if "pins" in settings:
        if not isinstance(settings["pins"], dict):
            raise ValueError("指定段号的读音记录已损坏，请重新保存")
        opts["pins"] = settings["pins"]
    return opts


def original_request(p, local, index):
    row = p["plan"][index]
    req = local.make(row)
    if req.get("replay"):
        return req  # A seed from an old, unlinked retake cannot override this recording.
    redo = p.get("speech_seeds", {}).get(str(index), {})
    if redo.get("request") == digest(req):
        req = local.make(dict(row, seed=redo["seed"]))
    return req


def original_requests(p, local):
    return [original_request(p, local, i) for i in range(len(p["plan"]))]


def _entries(jobs, progress):
    entries = []
    for project, folder, local, requests in jobs:
        plan = project["plan"]
        opts = options(project)
        lines, pins = review.compile_readings(
            plan, opts["glossary"], opts["infer"], opts.get("pins", {})
        )
        if pins:
            opts["pins"] = pins
        if len(requests) != len(plan) or not plan:
            raise ValueError("请求与剧本段数不符")
        rows = []
        for i, (item, req) in enumerate(zip(plan, requests)):
            if req != local.make(dict(item, seed=req["seed"])):
                raise ValueError("合成请求与原计划不一致")
            line = lines[i]
            link = req.get("replay")
            source = link["source_index"] if link else None
            if link:
                if not 1 <= source <= i or digest(requests[source - 1]) != link["source"]:
                    raise ValueError(f"第 {i + 1} 段的录制来源已改变，请重新核对回放")
                # A pronunciation change belongs to the recording, not its loudspeaker.
                if str(i + 1) in pins and line != lines[source - 1]:
                    raise ValueError(f"第 {i + 1} 段为录音回放，请在第 {source} 段设置读音")
                line = lines[source - 1]
            rows.append(
                {
                    "index": i + 1,
                    "speaker": item["speaker"],
                    "line": line,
                    "before": {"requests": [req]},
                    "attempts": [],
                    **({"source_index": source, "derived": []} if link else {}),
                }
            )
        entries.append(
            {"p": project, "folder": folder, "local": local, "rows": rows, "opts": opts}
        )
    return entries


def _review(entries, signature, rounds, progress):
    local = entries[0]["local"]
    tasks = [
        (e["folder"], row["before"]["key"], row["line"], row["before"])
        for e in entries
        for row in e["rows"]
    ]
    progress(f"核对原版台词与声学特征 · 共 {len(tasks)} 段")
    inspect_batch(local, signature, tasks, progress)

    for e in entries:
        # Hearing an earlier take is not a new performance by that character.
        acted = [row for row in e["rows"] if "source_index" not in row]
        plan = [
            dict(e["p"]["plan"][row["index"] - 1], voice=row["before"]["requests"][0]["voice"])
            for row in acted
        ]
        evidence = [row["before"]["evidence"] for row in acted]
        norms = review.voice_norms(plan, evidence)
        for row in e["rows"]:
            row.update(goals={}, accepted_round=0)
        extra = (review.listening_goals(plan, acted)
                 if e["local"].cfg.get("tts_engine") == "breeze" else None)
        for i, row in enumerate(acted):
            risk = review.intensity_risk(
                plan, i, evidence[i]["audio"], norms[plan[i]["voice"]]
            )
            row["goals"] = review.objectives(row["line"], evidence[i], risk)
            if extra and not row["goals"]:
                row["goals"].update(extra[i])
    for number in range(1, rounds + 1):
        work = []
        for e in entries:
            for row in e["rows"]:
                if row["goals"] and not row["accepted_round"]:
                    original = row["before"]
                    reqs = review.trial(
                        original["requests"][0],
                        row["line"],
                        original["evidence"],
                        row["goals"],
                        number,
                        row["attempts"][-1] if row["attempts"] else None,
                    )
                    work.append(
                        (e["folder"], row, {"number": number, "requests": reqs})
                    )
        if not work:
            break
        progress(f"配音质检第 {number} 轮 · 局部重合成 {len(work)} 段")
        synthesize(
            local,
            [
                (folder, req)
                for folder, _, attempt in work
                for req in attempt["requests"]
            ],
            progress,
        )
        tasks = [
            (folder, assemble(folder, attempt["requests"]), row["line"], attempt)
            for folder, row, attempt in work
        ]
        progress(f"配音质检第 {number} 轮 · 检查复读与情绪调整")
        inspect_batch(local, signature, tasks, progress)
        for folder, row, candidate in work:
            decision = review.adjudicate(
                row["before"]["evidence"], candidate["evidence"], row["goals"]
            )
            candidate.update(decision)
            row["attempts"].append(candidate)
            if decision["accepted"]:
                row["accepted_round"] = number
            tag = "采用" if decision["accepted"] else "回滚"
            progress(
                f"{folder.name[:10]} · 第 {row['index']} 段 {tag} · {decision['reasons'][0]}"
            )


    # Verify each available source choice in one ASR pass, including candidates
    # the listener may select later. These filtered variants are not TTS trials.
    tasks = []
    for e in entries:
        for row in e["rows"]:
            if "source_index" not in row:
                continue
            source = e["rows"][row["source_index"] - 1]
            row["source_round"] = source["accepted_round"]
            for take in source["attempts"]:
                _, variant = _playback(e["folder"], row["before"]["requests"][0], take, progress)
                row["derived"].append(variant)
                tasks.append((e["folder"], variant["key"], row["line"], variant))
    if tasks:
        progress(f"核对录音回放 · {len(tasks)} 条源录音候选")
        inspect_batch(local, signature, tasks, progress)


def retained(row):
    return local_choice(row, row.get("source_round", row["accepted_round"]))


def _trace_recordings(audio, rows, choices=None):
    """Tie the mixed master to the checked source and the filtered take it actually used."""
    for row, record in zip(rows, audio["records"]):
        if "source_index" not in row:
            continue
        number = 0 if choices is None else chosen_round(row, choices)
        source = local_choice(rows[row["source_index"] - 1], number)
        take = local_choice(row, number)
        if (record["key"] != take["key"] or source["key"] != take["source_key"]
                or source["sha256"] != take["source_sha256"]
                or audio["records"][row["source_index"] - 1]["key"] != source["key"]):
            raise ValueError(f"第 {row['index']} 段回放与所选源录音不符，请重新合成")
        record.update(source_index=row["source_index"], source_round=number,
                      source_key=source["key"], source_sha256=source["sha256"],
                      sha256=take["sha256"], evidence=take["evidence"])


def publish(entry, signature, rounds):
    project, folder = entry["p"], entry["folder"]
    rows = entry["rows"]
    for row in rows:
        chosen = retained(row)
        row["selected"] = chosen["key"]
        row["selected_sha256"] = chosen["sha256"]
        row["attention"] = review.attention(chosen["evidence"])
        if row["goals"] and not row["accepted_round"]:
            row["attention"].append("未通过复检，保留原句")
        if (
            "pronunciation" in row["goals"]
            and not chosen["evidence"]["text"]["ambiguous"]
        ):
            row["attention"].append("请听辨指定词的声调")
    summary = {
        "total": len(rows),
        "flagged": sum(bool(r["goals"]) for r in rows),
        "changed": sum(bool(r["accepted_round"]) for r in rows),
        "rejected": sum(not c["accepted"] for r in rows for c in r["attempts"]),
        "trials": sum(len(r["attempts"]) for r in rows),
        "attention": sum(bool(r["attention"]) for r in rows),
    }
    before = entry["before"]
    after = (
        mix(folder, project["plan"], [r["selected"] for r in rows], entry["local"].cfg["tts_engine"])
        if summary["changed"]
        else before
    )
    _trace_recordings(before, rows)
    _trace_recordings(after, rows, {})
    report = {
        "version": review.VERSION,
        "asr_signature": signature,
        "rounds": rounds,
        "plan": digest(project["plan"]),
        "options": entry["opts"],
        "summary": summary,
        "rows": rows,
        "before": before,
        "after": after,
    }
    if entry["opts"].get("glossary"):
        report["glossary_version"] = 2
    report_id = digest(report)
    save(folder / ("review-" + report_id + ".json"), report)
    info = {
        "summary": summary,
        "report": report_id,
        "active": "after",
        "completed": True,
    }
    project.update(status="已合成", audio=dict(after, quality=info))


def run_batch(jobs, progress, strict=False):
    if not jobs:
        raise ValueError("缺少合成任务")
    local = jobs[0][2]
    for _, _, other, _ in jobs:
        validate_review(other.cfg)
        if (
            not other.cfg.get("quality_enabled")
            or other.cfg["tts_engine"] not in ("index_tts2", "breeze")
            or other.cfg != local.cfg
            or other.bank.root != local.bank.root
            or other.model != local.model
        ):
            raise ValueError("批次必须使用同一套本地语音后端、音色库与质检配置")
    rounds = local.cfg.get("quality_rounds", 2)
    entries = _entries(jobs, progress)
    base = [(folder, req) for _, folder, _, reqs in jobs for req in reqs if not req.get("replay")]
    progress("合成优化前的原版")
    synthesize(local, base, progress)
    for e in entries:
        keys = []
        for row in e["rows"]:
            before = row["before"]
            request = before["requests"][0]
            if "source_index" in row:
                source = e["rows"][row["source_index"] - 1]["before"]
                _, derived = _playback(e["folder"], request, source, progress)
                before.update(derived)
            else:
                before["key"] = digest(request)
            keys.append(before["key"])
        e["before"] = mix(e["folder"], e["p"]["plan"], keys, local.cfg["tts_engine"])
    try:
        signature = asr_signature(local.cfg)
        _review(entries, signature, rounds, progress)
        for e in entries:
            publish(e, signature, rounds)
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        if strict:
            raise
        # Never label an interrupted ASR or model job as a successful check.
        for e in entries:
            p = e["p"]
            previous = p.get("audio", {})
            if previous.get("quality", {}).get("completed"):
                raise RuntimeError(
                    "本次质检未完成，沿用上次成品。" + str(exc)[:250]
                ) from exc
            info = {"completed": False, "error": str(exc)[:320]}
            p.update(status="配音待复核", audio=dict(e["before"], quality=info))
        progress("已保留原版，质检未完成")


def load_report(project, folder):
    import re

    key = project["audio"].get("quality", {}).get("report", "")
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("此作品暂无配音质检记录")
    report = read(folder / ("review-" + key + ".json"))
    if (
        digest(report) != key
        or report.get("plan") != digest(project["plan"])
        or len(report.get("rows", [])) != len(project["plan"])
    ):
        raise ValueError("报告不完整或演绎计划已改变，请重新合成")
    if project["audio"].get("backend") == "breeze":
        for plan, row in zip(project["plan"], report["rows"]):
            if plan.get("replay_of") and "source_index" not in row:
                raise ValueError("旧报告没有记录回放与源录音的对应关系，请重新合成整剧")
    for ver in ("before", "after"):
        info = report[ver]
        if not re.fullmatch(r"[0-9a-f]{64}\.wav", info["file"]) or len(
            info["starts"]
        ) != len(report["rows"]):
            raise ValueError("质检音轨格式不正确")
    return report


def local_choice(entry, number):
    candidates = entry.get("derived", entry["attempts"])
    if type(number) is not int or not 0 <= number <= len(candidates):
        raise ValueError("该段没有对应的试读轮次")
    return candidates[number - 1] if number else entry["before"]


def chosen_round(row, choices):
    index = row.get("source_index", row["index"])
    return choices.get(str(index), row.get("source_round", row["accepted_round"]))


def checked_candidate(folder, entry, number):
    """Never substitute a new waveform under an already adjudicated receipt."""
    import re

    take = local_choice(entry, number)
    key = take["key"]
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("无效的候选编号")
    path = folder / "cache" / (key + ".wav")
    if not cached_clip(path) or sha256(path.read_bytes()).hexdigest() != take["sha256"]:
        raise ValueError("本句缓存已清理或变化。请先重合成整剧，再试听和选择候选。")
    return path


def listen_candidate(folder, report, index, number):
    import io

    path = checked_candidate(folder, report["rows"][index], number)
    data = checked_audio(*sf.read(path, dtype="float32"))
    # Present rejected candidates at the baseline mix gain, with a peak safeguard.
    data *= min(report["before"]["gain"], 0.97 / float(np.max(np.abs(data))))
    buf = io.BytesIO()
    sf.write(buf, data, RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def manual_choice(project, folder, index, number):
    """Create a third, explicitly human-selected mix. The automatic report stays immutable."""
    report = load_report(project, folder)
    info = project["audio"]["quality"].copy()
    choices = dict(info.get("choices", {}))
    if type(index) is not int or not 0 <= index < len(report["rows"]):
        raise ValueError("段号无效")
    row = report["rows"][index]
    if "source_index" in row:
        raise ValueError(f"回放跟随第 {row['source_index']} 段，请在原录音上选择候选")
    if number == row["accepted_round"]:
        choices.pop(str(index + 1), None)
    else:
        local_choice(row, number)
        choices[str(index + 1)] = number
    if not choices:
        info.pop("manual", None)
        info.pop("choices", None)
        select_version(project, folder, "after")
        project["audio"]["quality"] = dict(info, active="after")
        return
    keys = []
    for r in report["rows"]:
        selected = chosen_round(r, choices)
        keys.append(checked_candidate(folder, r, selected).stem)
    audio = mix(folder, project["plan"], keys, project["audio"].get("backend", "index_tts2"))
    _trace_recordings(audio, report["rows"], choices)
    audit = {"report": info["report"], "choices": choices, "audio": audio}
    save(folder / ("manual-" + digest(audit) + ".json"), audit)
    project["audio"] = dict(
        audio, quality=dict(info, manual=audio, choices=choices, active="manual")
    )


def select_version(project, folder, version):
    if version not in ("before", "after", "manual"):
        raise ValueError("无效版本")
    report = load_report(project, folder)
    info = (
        project["audio"]["quality"].get("manual")
        if version == "manual"
        else report[version]
    )
    import re

    if not info or not re.fullmatch(r"[0-9a-f]{64}\.wav", info["file"]):
        raise ValueError("无有效的对应成品")
    path = folder / info["file"]
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("对应整剧文件缺失或已变更，请重新合成")
    project["audio"] = dict(
        info, quality=dict(project["audio"]["quality"], active=version)
    )
    return path


def render_reviewed(p, folder, local, progress, index=-1, force=False):
    import secrets

    if index < 0:
        run_batch([(p, folder, local, original_requests(p, local))], progress)
        return str(folder / p["audio"]["file"])
    # A preview never runs the entire loop. Reuse the selected candidate when available.
    row = p["plan"][index]
    if force:
        req = local.make(row)
        if req.get("replay"):
            raise ValueError(f"回放跟随第 {req['replay']['source_index']} 段，请重配原录音")
        p.setdefault("speech_seeds", {})[str(index)] = {
            "request": digest(req),
            "seed": secrets.randbits(32),
        }
        p["audio"] = {}
    req = original_request(p, local, index)
    info = p.get("audio", {}).get("quality", {})
    if info.get("completed") and info.get("active") in ("before", "after", "manual"):
        report = load_report(p, folder)
        entry = report["rows"][index]
        if req == entry["before"]["requests"][0] and options(p) == report["options"]:
            choices = info["choices"] if info["active"] == "manual" else {}
            number = 0 if info["active"] == "before" else chosen_round(entry, choices)
            try:
                return str(checked_candidate(folder, entry, number))
            except ValueError:
                # After a cache clean, take the exact slice of the saved mix instead.
                path = select_version(p, folder, info["active"])
                rec = p["audio"]["records"][index]
                data, rate = sf.read(
                    path,
                    start=rec["start_sample"],
                    stop=rec["end_sample"],
                    dtype="float32",
                )
                sample = (
                    folder / "cache" / (digest([p["audio"]["sha256"], index]) + ".wav")
                )
                sample.parent.mkdir(exist_ok=True)
                write_wav(sample, checked_audio(data, rate))
                return str(sample)
    if req.get("replay"):
        requests = {index: req}
        prepare_replays(local, folder, requests, progress)
        req = requests[index]
    else:
        synthesize(local, [(folder, req)], progress)
    return str(folder / "cache" / (digest(req) + ".wav"))
