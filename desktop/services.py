"""One background process per job. Secrets never enter project files or argv."""

import os
import hashlib
import copy
import re
from pathlib import Path
from audio_drama.review_state import current_review, decision_score, pin_legacy_review
import win32cred
import run_receipts
from studio_data import (
    review_route,
    read,
    save,
    assign,
    cached_clip,
    verdict,
    snapshot,
    bounds,
    size,
    validate,
    clear_media,
    digest,
)


def credential(role, url="", new=None):
    target = "IterDrama/" + role + "/" + hashlib.sha256(url.encode()).hexdigest()[:16]
    try:
        if new is None:
            return win32cred.CredRead(target, 1)["CredentialBlob"].decode("utf-16-le")
        if new:
            win32cred.CredWrite(
                dict(
                    Type=1,
                    TargetName=target,
                    UserName=role,
                    CredentialBlob=new,
                    Persist=win32cred.CRED_PERSIST_LOCAL_MACHINE,
                )
            )
        else:
            win32cred.CredDelete(target, 1)
    except Exception as exc:
        if getattr(exc, "winerror", None) != 1168 and exc.args[0] != 1168:
            raise
        return ""


def connect(role, config, progress=None):
    if role == "evaluator":
        route = review_route(config)
        if route == "codex":
            # No API key lookup, gateway fallback, or local HTTP relay.
            from native_codex import client
            return client(config[role], progress)
        if route != "api":
            raise ValueError("请在系统设置中明确选择评审通道")
    from openai import OpenAI

    from audio_drama.model_router import local_endpoint

    url = config[role + "_url"]
    if not url:
        raise ValueError("请先在系统设置中填写接口地址，或为评审选择 Codex CLI")
    is_local = local_endpoint(url)
    key = credential(role, url) or ("local-loopback" if is_local else os.getenv("ITERDRAMA_" + role.upper() + "_KEY"))
    if not key:
        raise ValueError(
            "请在设置中填写并保存" + ("写作" if role == "writer" else "评审") + "密钥"
        )
    from openai import DefaultHttpxClient

    count = 0

    def on_request(request):
        nonlocal count
        count += 1
        if progress:
            title = "评审与核验" if role == "evaluator" else "生成与修订"
            progress(f"{title} · {config[role]} · 第 {count} 次请求")

    transport = DefaultHttpxClient(
        event_hooks={"request": [on_request],
                     "response": [lambda response: run_receipts.response(role, count, response)]},
        trust_env=not is_local, follow_redirects=not is_local
    )
    return OpenAI(
        base_url=url, api_key=key, timeout=300, max_retries=0, http_client=transport
    )


def engine_story(p):
    from audio_drama.generator import _story_from_data

    validate(p["story"])
    if "设定已变更" in p.get("status", ""):
        pin_legacy_review(p)
    return _story_from_data(copy.deepcopy(p["story"]), p["target"])


def text_job(p, mode, config, progress):
    from audio_drama.orchestrator import run_loop
    from audio_drama.generator import generate_story, ensure_segment_ids

    evaluator = (
        None
        if mode == "generate" and not p.get("auto_review", True)
        else connect("evaluator", config, progress)
    )
    writer = None if mode == "check" else connect("writer", config, progress)
    low, high = bounds(p)
    premise = "。".join(
        x
        for x in [
            p["premise"],
            p["requirements"],
            f"篇幅 {low}–{high} 字符",
            p["genre"] if p["genre"] != "自定义" else "",
        ]
        if x
    )
    if mode == "generate":
        progress("正在生成初稿")
        title = p["title"]
        if title != "未命名作品":
            premise = "题名《" + title + "》。" + premise
        story = ensure_segment_ids(
            generate_story(
                premise,
                p["cast"],
                word_count=p["target"],
                client=writer,
                model=config["writer"],
                enable_story_core=True,
            )[0]
        )
        p["story"] = story.as_dict()
        p["status"] = "初稿待评审"
        p["title"] = story.title
        p["voices"] = assign(p["story"])
        clear_media(p)
        snapshot(p, "初稿")
        if evaluator is None:
            p.update(stop="已生成初稿，尚未评审", models={"writer": config["writer"]})
            progress(p["stop"], p)
            return
        progress("初稿已保存，开始事实核查", p)
    else:
        story = engine_story(p)
    p["stop"] = ""
    prefix = "评审" if mode == "check" else "优化"

    recorded = set()

    def record(r):
        row = r.story.as_dict()
        token=(r.iteration, r.decision, r.accepted, repr(row))
        if token in recorded:
            return
        recorded.add(token)
        # Reading a legacy script assigns evidence IDs in memory. It must not
        # invalidate its recordings or silently rewrite the user's document.
        if mode == "check" or (r.iteration == 1 and r.accepted):
            row = p["story"]
        phase = {"active":" · 主动改稿", "craft":" · 表现力改稿", "compression":" · 篇幅补救","local":" · 局部补救"}.get(getattr(r,"phase",""),"")
        evaluation = r.evaluation.as_dict()
        record_row = snapshot(
            p,
            f"{prefix} · 第 {r.iteration} 轮{phase}",
            evaluation,
            r.accepted,
            r.decision,
            row,
        )
        # A checkpoint is recoverable, but it is not yet a final release decision.
        record_row["text_passed"] = False
        if r.accepted:
            p["status"] = "评审中"
        if r.accepted and row != p["story"]:
            voices = assign(row)
            p["voices"] = {k: p["voices"].get(k, v) for k, v in voices.items()}
            p["story"] = row
            clear_media(p)
        progress(
            f"第 {r.iteration} 轮   判定分 {decision_score(evaluation):.3f}   "
            + ("已接受" if r.accepted else verdict(False, evaluation)),
            p,
        )

    def stage(i, name, *_):
        if name == "editing":
            progress(f"第 {i} 轮   正在通读全稿，检查人物、节奏和结尾")

    progress("正在核对因果、角色知情与正文证据")
    result = run_loop(
        premise=premise,
        character_specs=p["cast"],
        word_count=p["target"],
        seed_story=story,
        hard_requirements=p["requirements"],
        quality_threshold=p["threshold"],
        max_iterations=1 if mode == "check" else p["limit"],
        on_iteration=record,
        active_revision=mode != "check" and p.get("active_revision", True),
        whole_revision=p.get("whole_revision", True),
        on_stage=stage,
        verbose=False,
        writer_client=writer,
        writer_model=config["writer"],
        evaluator_client=evaluator,
        evaluator_model=config["evaluator"],
    )
    fits = low <= size(p["story"]) <= high
    p["status"] = "已达标" if result.passed and fits else "待审稿"
    p["stop"] = result.stop_reason if mode != "check" else "单次评审完成"
    if not fits:
        p["stop"] += f" · 当前篇幅超出 {low}–{high} 字符范围"
    last = current_review(p)
    retained = last["evaluation"] if last else {}
    if not last:
        p.update(status="验收待核", stop="本次未取得与当前稿一致的有效评审")
    closure = retained.get("fact_audit", {}).get("closure_check") or {}
    if closure.get("classification_conflicts"):
        p["status"] = "验收待核"
        p["stop"] += " · 终局事实与听觉判断不一致，须复核"
    pending = retained.get("fact_audit", {}).get("pending_hard_requirements", [])
    if pending:
        p["status"] = "验收待核"
        p["stop"] += f" · {len(pending)} 条硬要求未确认，不予放行"
    if last:
        last["text_passed"] = p["status"] == "已达标"
    p["models"] = {role: config[role] for role in ("writer", "evaluator")}


def scene_bindings(story, plan, overrides=None):
    """A saved workbench selection belongs to this exact planned line."""
    from emotion_arc.voice_scene import analyze, bind_timeline, scene_rows, CHANNELS
    scenes = analyze(scene_rows(story), overrides)
    if len(scenes) != len(plan):
        raise ValueError("场景和计划长度不一致")
    for item, scene in zip(plan, scenes):
        manual = item.get("scene_choice")
        if not manual:
            continue
        if (not isinstance(manual, dict) or manual.get("channel") not in CHANNELS
                or manual.get("speaker") != item["speaker"] or item["speaker"] == "narrator"
                or manual.get("text") != item["text"]
                or manual.get("segment_id") != scene["segment_id"]):
            raise ValueError("本句发声设置已经失效，请改回自动或重新选择")
        scene.update(channel=manual["channel"], selected_by="user")
        scene.pop("capture_mode", None)
        if manual["channel"] != "playback":
            scene.pop("recording_id", None)
    return bind_timeline(scene_rows(story), scenes)


def direct(p, config, progress):
    from emotion_arc.arc_predictor import predict_emotion_arc
    from emotion_arc.performance_plan import build_performance_plan, validate_plan

    client = connect(
        "writer",
        config,
        lambda t: progress("情绪曲线与逐句导演 · " + t.split(" · ", 1)[-1]),
    )
    model = config["writer"]
    progress("预测全剧情绪曲线")
    story = engine_story(p)
    text = "\n".join(s.speaker + "：" + s.text for s in story.segments)
    arc = predict_emotion_arc(text, story.title, client=client, model_name=model)
    progress("结合全剧曲线、角色前态与上下文规划台词")
    extra = {}
    if config.get("tts_engine") == "breeze":
        from emotion_arc.voice_scene import analyze, scene_rows
        extra["voice_scenes"] = analyze(scene_rows(story), p.get("scene_overrides"))
    plan = build_performance_plan(
        story, p["voices"], arc=arc, client=client, model=model, **extra
    )
    if extra:
        from emotion_arc.breeze_acting import prepare_plan
        plan = prepare_plan(plan, extra["voice_scenes"])
    validate_plan(story, p["voices"], plan)
    p.update(arc=arc.as_dict(), plan=plan, audio={}, status="待确认配音")


def request_for(row):
    from dialogue.audition_backends import compile_request

    request = compile_request(row, "doubao", row["voice"])
    request["payload"]["user"] = {"uid": "audio-drama"}
    return request


def prepare_render_plan(p, folder, local_requests, preview=-1):
    """Use exactly the same scene, replay and acting rules for quotes and rendering."""
    from emotion_arc.performance_plan import validate_plan

    story = engine_story(p)
    plan = validate_plan(story, p["voices"], p["plan"])
    if local_requests and local_requests.cfg.get("tts_engine") == "breeze":
        # Rebind even saved plans. Changing the preceding stage direction must
        # invalidate the corresponding desktop clip and its review decision.
        scenes = scene_bindings(story, plan, p.get("scene_overrides"))
        from emotion_arc.breeze_acting import prepare_plan
        plan = prepare_plan(plan, scenes)
        p["plan"] = validate_plan(story, p["voices"], plan)
        if hasattr(local_requests, "bind_replays"):
            local_requests.bind_replays(p, folder, preview)
    return plan


def estimate_render(p, folder, config):
    """Read-only preflight, run in the worker so slow local services never block Qt."""
    from local_speech import LocalRequests, local, review_enabled, validate_review

    quality = review_enabled(config)
    if quality:
        validate_review(config)
    local_req = (LocalRequests(config, folder.parent, p.get("local_voices", {}))
                 if local(config) else None)
    plan = prepare_render_plan(p, folder, local_req)
    if quality:
        from voice_quality import original_requests
        requests = original_requests(p, local_req)
    else:
        requests = [local_req.make(row) if local_req else request_for(row) for row in plan]
    missing = {}
    for row, req in zip(plan, requests):
        if req.get("replay"):
            continue
        key = digest(req)
        if key not in missing and not cached_clip(folder / "cache" / (key + ".wav")):
            missing[key] = len(row["text"])
    return dict(count=len(missing), chars=sum(missing.values()), quality=quality)


def render(p, folder, index, progress, force=False, local_requests=None):
    from dialogue.doubao_tts import checked_audio, write_wav, join_segments
    from dialogue import audition_backends
    import numpy as np
    import soundfile as sf
    import pyloudnorm as pyln

    plan = prepare_render_plan(p, folder, local_requests, index)
    if local_requests:
        from local_speech import review_enabled
        if review_enabled(local_requests.cfg):
            from voice_quality import render_reviewed
            return render_reviewed(p, folder, local_requests, progress, index, force)
    cache = folder / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    records = []
    indices = [index] if index >= 0 else range(len(plan))
    requests = {
        i: (local_requests.make(plan[i]) if local_requests else request_for(plan[i]))
        for i in indices
    }
    if local_requests and getattr(local_requests, "replays", None):
        from voice_quality import prepare_replays
        prepare_replays(local_requests, folder, requests, progress, force=force)
    if local_requests:
        missing = {}
        for i, req in requests.items():
            key = digest(req)
            if force or not cached_clip(cache / (key + ".wav")):
                missing[key] = req
        keys = list(missing)

        def publish(n, audio):
            key = keys[n]
            path = cache / (key + ".wav")
            checksum = write_wav(path, checked_audio(audio, 32000))
            save(
                path.with_suffix(".json"),
                dict(status="已完成", request=missing[key], sha256=checksum),
            )

        if missing:
            local_requests.infer(list(missing.values()), publish, progress)
    for i in indices:
        row = plan[i]
        req = requests[i]
        key = digest(req)
        path = cache / (key + ".wav")
        meta = path.with_suffix(".json")
        progress(
            f"合成第 {i + 1} / {len(plan)} 段 · "
            + ("旁白" if row["speaker"] == "narrator" else row["speaker"])
        )
        reusable = (local_requests is not None or not force) and cached_clip(path)
        if local_requests and not reusable:
            raise RuntimeError("本地片段缓存校验失败，请重试")
        if not reusable:
            if not os.getenv("DOUBAO_API_KEY"):
                raise ValueError("请在设置中保存豆包密钥")
            save(meta, dict(status="请求中", request=req))
            audio = checked_audio(*audition_backends.synthesize(req))
            checksum = write_wav(path, audio)
            save(meta, dict(status="已完成", request=req, sha256=checksum))
        audio = checked_audio(*sf.read(path, dtype="float32"))
        if index >= 0:
            if force:
                p["audio"] = {}
            return str(path)
        parts.append(audio)
        records.append(dict(key=key, samples=len(audio)))
    mix_plan = plan
    if local_requests and local_requests.cfg.get("tts_engine") == "breeze":
        from emotion_arc.turn_timing import desktop_mix_plan
        mix_plan = desktop_mix_plan(plan, records)
    combined = join_segments(parts, mix_plan, records)
    if len(combined) > 16000:
        loud = pyln.Meter(32000).integrated_loudness(combined)
        if np.isfinite(loud):
            combined *= min(10 ** ((-23 - loud) / 20), 0.97 / np.max(np.abs(combined)))
    position = 0
    starts = []
    for row in records:
        starts.append(round(position / 32))
        position += row["samples"] + row["inserted_samples"]
    name = (
        digest([plan, records, hashlib.sha256(combined.tobytes()).hexdigest()]) + ".wav"
    )
    write_wav(folder / name, combined)
    p.update(
        status="已合成",
        audio=dict(
            file=name,
            duration=len(combined) / 32000,
            starts=starts,
            records=records,
            backend=(local_requests.cfg["tts_engine"] if local_requests else "doubao"),
        ),
    )
    return str(folder / name)


def worker(job_path):
    job_path = Path(job_path)
    task = read(job_path)
    p = task["project"]
    config = task["config"]
    mode = task["mode"]
    run_receipts.begin(job_path, mode)
    out = job_path.with_suffix(".state")

    def progress(text, project=None):
        if project:
            save(job_path.with_suffix(".checkpoint"), project)
        save(out, dict(message=text))

    try:
        audio = ""
        if mode in ("generate", "check", "optimize"):
            text_job(p, mode, config, progress)
        elif mode == "estimate":
            progress("正在核对语音服务、演绎与片段缓存")
            estimate = estimate_render(p, job_path.parents[1], config)
            save(out, dict(done=True, estimate=estimate, message="合成前检查已完成"))
            return
        elif mode == "direct":
            direct(p, config, progress)
        elif mode == "test_design":
            from dialogue.breeze import Breeze, LOCAL_URL, atomic_write, wav_bytes
            from emotion_arc.breeze_cast import design_prompt, reference_line
            if config.get("tts_engine") != "breeze":
                raise ValueError("请切换到 Breeze 后再设计音色")
            progress("按画像生成临时参考音，试听后可保留")
            ref_text = reference_line(p)
            path = job_path.with_suffix(".wav")
            with Breeze(job_path.parents[1]/".breeze-cache", config.get("breeze_url", LOCAL_URL)) as client:
                client.on_wait = progress
                samples, receipt = client.speak(ref_text, design_prompt(p), cfg=4, seed=p["seed"])
                run_receipts.speech(receipt)
            atomic_write(path, wav_bytes(samples))
            save(out, dict(done=True, audio=str(path), text=ref_text, message="试听候选后可加入语音库"))
            return
        elif (
            mode in ("preview", "render", "redo", "test_voice")
            and config.get("tts_engine", "doubao") != "doubao"
        ):
            from local_speech import LocalRequests

            base = job_path.parents[1] if mode == "test_voice" else job_path.parents[2]
            if mode == "test_voice":
                requests = LocalRequests(config, base, {"sample": p["voice"]})
                item = requests.make(
                    dict(
                        text=p["text"],
                        speaker="sample",
                        emotion="neutral",
                        speed=1.0,
                        intensity=0.3,
                    )
                )
                from dialogue.doubao_tts import checked_audio, write_wav

                path = job_path.with_suffix(".wav")
                requests.infer(
                    [item],
                    lambda n, a: write_wav(path, checked_audio(a, 32000)),
                    progress,
                )
                save(
                    out,
                    dict(done=True, audio=str(path), message="正在试听本地克隆音色"),
                )
                return
            requests = LocalRequests(config, base, p.get("local_voices", {}))
            audio = render(
                p,
                job_path.parents[1],
                task["index"],
                progress,
                mode == "redo",
                requests,
            )
        elif mode in ("preview", "render", "redo", "test_doubao"):
            os.environ["DOUBAO_API_KEY"] = credential("doubao") or os.getenv(
                "ITERDRAMA_DOUBAO_KEY", ""
            )
            if mode == "test_doubao":
                if not os.environ["DOUBAO_API_KEY"]:
                    raise ValueError("请填写豆包密钥")
                from dialogue import audition_backends as backend
                from dialogue.doubao_tts import checked_audio
                from studio_data import VOICES

                req = request_for(
                    dict(
                        text="你好。",
                        speaker="narrator",
                        voice=next(iter(VOICES)),
                        emotion="neutral",
                        speed=1.0,
                        delivery="自然朗读",
                        intensity=0.3,
                    )
                )
                checked_audio(*backend.synthesize(req))
            else:
                audio = render(
                    p, job_path.parent.parent, task["index"], progress, mode == "redo"
                )
        elif mode == "test_voice":
            from dialogue import audition_backends
            from dialogue.doubao_tts import checked_audio, write_wav

            os.environ["DOUBAO_API_KEY"] = credential("doubao") or os.getenv(
                "ITERDRAMA_DOUBAO_KEY", ""
            )
            if not os.environ["DOUBAO_API_KEY"]:
                raise ValueError("请先填写豆包密钥")
            req = request_for(
                dict(
                    text=p["text"],
                    speaker="narrator",
                    voice=p["voice"],
                    emotion="neutral",
                    speed=1.0,
                    delivery="自然朗读",
                    intensity=0.3,
                )
            )
            path = job_path.with_suffix(".wav")
            write_wav(path, checked_audio(*audition_backends.synthesize(req)))
            save(out, dict(done=True, audio=str(path), message="正在试听音色"))
            return
        elif mode.startswith("test_"):
            role = mode[5:]
            response = connect(role, config).chat.completions.create(
                model=config[role],
                messages=[dict(role="user", content="Reply OK")],
                max_tokens=64,
            )
            if not response.choices:
                raise RuntimeError("接口没有返回结果")
            channel = ("Codex CLI · " if role == "evaluator" and review_route(config) == "codex" else "")
            save(out, dict(done=True, message="连接成功 · " + channel + response.model))
            return
        msg = "已完成"
        if mode=="render":
            info = p.get("audio",{}).get("quality",{})
            if info.get("completed"):
                counts = info["summary"]
                msg = (f"已质检 {counts['total']} 段，采用 {counts['changed']} 段，"
                       f"回滚 {counts['rejected']} 次。建议复听 {counts.get('attention', 0)} 段。")
            elif info.get("error"):
                msg = "已合成原版，质检未完成。请查看配音质检。"
        save(
            out,
            dict(
                done=True,
                project=p,
                audio=audio,
                message="连接成功"
                if mode.startswith("test")
                else p.get("stop")
                if mode in ("generate", "optimize", "check")
                else msg,
            ),
        )
    except Exception as exc:
        code = getattr(exc, "status_code", None)
        detail = type(exc).__name__
        if config.get("tts_engine") == "breeze" and "无法连接 Breeze" in str(exc):
            detail = "无法连接 Breeze TTS 2，请启动本机服务并在系统设置核对端口"
        elif isinstance(exc, (ValueError, RuntimeError)) and not re.search(
            r"(?i)authorization|bearer|api.key|https?://|sk-", str(exc)
        ):
            detail = str(exc)[:240] or detail
        elif code:
            hint = {
                401: "请核对当前模型接口保存的密钥",
                402: "服务额度不足，请核对账户余额",
                403: "请确认当前账号有模型调用权限",
                404: "请核对接口地址和模型名称",
                429: "服务请求过多，请稍后重试",
            }.get(code, "请检查对应模型或服务")
            if code in (400, 402, 403, 429):
                body = getattr(exc, "body", None)
                if isinstance(body, dict):
                    info = body.get("error", body)
                    if isinstance(info, dict):
                        info = str(info.get("code", "")) + " " + str(info.get("message", ""))
                    if re.search(r"insufficient[_ ](?:account[_ ])?(?:balance|quota|credits?)|余额不足|欠费", str(info), re.I):
                        hint = "服务额度不足，请核对账户余额或更换可用的同模型接口"
            detail = f"HTTP {code} · {hint}"
        else:
            detail += "。请检查设置、网络或片段内容后重试"
        save(out, dict(error=True, message=detail.rstrip("。") + "。"))
