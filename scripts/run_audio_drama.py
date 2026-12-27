#!/usr/bin/env python3
"""Generate, review and render a play, or resume from a structured manuscript."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audio_drama import __version__
from audio_drama.agents import AgentRole, CollaborationTrace, summarize_story
from audio_drama.config import Config
from audio_drama.generator import _story_from_data, ensure_segment_ids, generate_story
from audio_drama.model_router import get_model
from audio_drama.orchestrator import run_loop
from audio_drama.review_state import review_key
from audio_drama.rubric import DEFAULT_THRESHOLD


def _import_synthesize():
    from audio_drama.atts_bridge import synthesize_story

    return synthesize_story


def parse_characters(spec):
    """Split cast members, preserving commas inside an actor's profile."""
    parts, start, depth = [], 0, 0
    for i, ch in enumerate(spec + "\n"):
        if ch in "(（":
            depth += 1
        elif ch in ")）":
            depth -= 1
        if depth < 0:
            raise ValueError("角色设定中的括号不匹配")
        if depth or ch not in ",，;；\n":
            continue
        entry, start = spec[start:i].strip(), i + 1
        if not entry:
            continue
        match = re.fullmatch(r"(.+?)\s*[(（](.+)[)）]", entry)
        if match:
            fields = [w.strip() for w in re.split("[,，]", match[2]) if w.strip()]
            entry = match[1].strip() + "：" + "，".join(fields) + "。"
        parts.append(entry)
    if depth:
        raise ValueError("角色设定中的括号不匹配")
    return "\n".join(parts)


def parse_voice_map(spec):
    result = {}
    for entry in re.split("[,，]", spec):
        if not entry.strip():
            continue
        key, _, value = (part.strip() for part in entry.partition("="))
        if not key or not value or key in result:
            raise ValueError("音色映射请使用 角色=音色编号，角色名不能重复")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8-sig"))


def write_json(path, data):
    """A failed serialization or interrupted run must not truncate the previous story."""
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
        except OSError:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def story_from_payload(data):
    if not isinstance(data, dict) or not isinstance(data.get("story", data), dict):
        raise ValueError("请输入剧本 JSON 或包含 story 的完整工程")
    source = data.get("story", data)
    return _story_from_data(source, source.get("word_count", 0))


def load_story_from_json(path):
    return story_from_payload(read_json(path))


def parser_for_cli():
    parser = argparse.ArgumentParser(description="IterDrama · 剧本生成、反馈评审与配音")
    parser.add_argument("--premise", default="", help="故事前提/主题")
    parser.add_argument("--characters", default="", help="例：阿明(男,青年,谨慎),小禾(女,成年,开朗)")
    parser.add_argument("--voice-map", default="", help="手动音色映射（角色=voice_type）")
    parser.add_argument("--threshold", type=float, help="八维均分阈值（默认 4.0）")
    parser.add_argument("--targeted-revision", action="store_true", help="主动编辑使用原有定点与分步修订")
    parser.add_argument("--focused-revision", action="store_true", help="使用旧版定向修订，关闭主动编辑")
    parser.add_argument("--whole-revision", action="store_true", help="启用主动编辑和整体改稿")
    parser.add_argument("--max-iters", type=int, help="最大轮次含初稿，沿用工程设置，新稿默认 5")
    parser.add_argument("--word-count", type=int, help="目标字数（默认 1200）")
    parser.add_argument("--fast", action="store_true", help="快速模式（跳过 Evaluator 循环）")
    parser.add_argument(
        "--no-audio", action="store_true", help="跳过配音，已有剧本在未指定 --revise 时只做本地校验"
    )
    parser.add_argument("--from-json", default="", help="载入 JSON 剧本或工作台工程，默认保留原文")
    parser.add_argument("--output", "-o", default="", help="输出音频路径")
    parser.add_argument("--cpu", action="store_true", help="强制 CPU 推理")
    parser.add_argument(
        "--tts-backend",
        default=Config().TTS_BACKEND,
        choices=[
            "breeze",
            "breezetts",
            "breeze_tts2",
            "doubao",
            "minimax",
            "indextts25",
            "indextts",
            "cosyvoice",
        ],
        help="TTS 后端（默认 Breeze TTS 2）",
    )
    parser.add_argument("--breeze-url", help="本机 Breeze 服务地址，默认 http://127.0.0.1:7860")
    parser.add_argument("--voices", "--breeze-voices", help="Breeze 参考音色表 voices.json")
    parser.add_argument("--plan", help="复用指定的逐句演绎计划 JSON")
    parser.add_argument("--scenes", help="可选的 Breeze 场景校正表，按稳定片段 ID 绑定")
    parser.add_argument("--overrides", help="Breeze 分段重配表 JSON（按 segment_id）")
    parser.add_argument("--trace", default="", help="保存多模型/agent 协作轨迹 JSON（默认不保存）")

    parser.add_argument("--neutral", action="store_true", help="使用中性基线，跳过角色演绎规划")
    parser.add_argument("--retry-failed", action="store_true", help="豆包显式重试此前失败或中断的请求")
    parser.add_argument("--replan", action="store_true", help="重新规划情绪；默认优先复用保存计划")
    parser.add_argument("--no-resume", action="store_true", help="不复用已合成片段缓存")
    parser.add_argument("--version", action="version", version=f"IterDrama {__version__}")
    parser.add_argument(
        "--revise", action="store_true", help="从已有 JSON 启动评审与修订，配合 --max-iters 1 仅评审"
    )
    parser.add_argument("--requirements", help="必须逐项核对的硬要求，支持多行")
    parser.add_argument("--require-pass", action="store_true", help="未达标时保留文本并停止合成，退出码 3")
    parser.add_argument("--story-out", help="保存保留稿 JSON，默认生成时写入 audio_drama_story.json")
    parser.add_argument("--review-out", help="保存可导入工作台的本次评审工程，包含候选、判定和原分")
    return parser


def parse_args(argv=None):
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    if not args.from_json and not args.premise.strip():
        parser.error("请提供 --premise 或 --from-json")
    if args.from_json and args.fast:
        parser.error("已有剧本无需 --fast，使用 --revise 可以重新评审")
    if args.revise and not args.from_json:
        parser.error("--revise 需要 --from-json")
    if args.from_json and not args.revise and (args.premise or args.requirements or args.characters):
        parser.error("从已有稿件重新评审请加 --revise")
    if (args.review_out or args.require_pass) and (args.fast or (args.from_json and not args.revise)):
        parser.error("--review-out 和 --require-pass 需要运行反馈循环")
    if (args.max_iters is not None and args.max_iters < 1) or (
        args.threshold is not None and not 0 <= args.threshold <= 5
    ):
        parser.error("最大轮数至少为 1，判定分门槛须在 0 到 5 之间")
    if args.word_count is not None and args.word_count <= 0:
        parser.error("目标字数须为正整数")
    if sum((args.focused_revision, args.targeted_revision, args.whole_revision)) > 1:
        parser.error("请只选择一种修订模式")
    if sum(bool(x) for x in (args.plan, args.replan, args.neutral)) > 1:
        parser.error("--plan、--replan 和 --neutral 只能选择一项")
    args.breeze = args.tts_backend in ("breeze", "breezetts", "breeze_tts2")
    if not args.breeze and (args.breeze_url or args.voices or args.overrides or args.scenes):
        parser.error("Breeze 参数只能用于 Breeze TTS 2")
    if not args.no_audio and args.breeze and args.output and Path(args.output).suffix.lower() != ".wav":
        parser.error("Breeze 输出请使用 .wav 后缀")
    if not args.story_out and (args.revise or not args.from_json):
        args.story_out = (
            str(Path(args.from_json).with_suffix(".revised.json"))
            if args.revise
            else "audio_drama_story.json"
        )
    args.output = args.output or "audio_drama_output.wav"
    paths = [args.story_out, args.review_out, args.trace]
    if not args.no_audio:
        paths.extend([args.output, args.output + ".manifest.json"])
    inputs = [args.from_json, args.plan, args.voices, args.scenes, args.overrides]
    outputs = [Path(n).expanduser().resolve() for n in paths if n]
    if len(outputs) != len(set(outputs)) or set(outputs) & {
        Path(n).expanduser().resolve() for n in inputs if n
    }:
        parser.error("请为原稿、保留稿、评审记录、轨迹和音频选择不同的路径")
    return args


def review_project(result, brief):
    """The exported history is for this run only. Never append to the input file."""
    project = dict(
        brief,
        title=result.story.title,
        story=result.story.as_dict(),
        history=[],
        stop=result.stop_reason,
        models={r: get_model(r) for r in ("writer", "evaluator")},
    )
    key = review_key(project)
    for row in result.iterations:
        project["history"].append(
            dict(
                label=f"优化 · 第 {row.iteration} 轮",
                story=row.story.as_dict(),
                evaluation=row.evaluation.as_dict(),
                accepted=row.accepted,
                decision=row.decision,
                phase=row.phase,
                review_key=key,
            )
        )
    for entry in reversed(project["history"]):
        if entry["accepted"]:
            entry["text_passed"] = result.passed
            break
    return project


def prepare_story(args, saved, trace):
    seed = None
    if args.from_json:
        seed = story_from_payload(saved)
        if trace:
            trace.record(AgentRole.WRITER, "load_structured_script", args.from_json, summarize_story(seed))
        if not args.revise:
            return seed, None
    # Explicit flags override the brief of an imported Studio project.
    target = args.word_count or saved.get("target", (seed and seed.word_count) or 1200)
    limit = args.max_iters if args.max_iters is not None else saved.get("limit", 5)
    active = saved.get("active_revision", True)
    whole = saved.get("whole_revision", True)
    if args.whole_revision or args.targeted_revision or args.focused_revision:
        active, whole = not args.focused_revision, args.whole_revision
    if type(limit) is not int or limit < 1 or type(active) is not bool or type(whole) is not bool:
        raise ValueError("请检查工程的 limit、active_revision 和 whole_revision 设置")
    threshold = args.threshold if args.threshold is not None else saved.get("threshold", DEFAULT_THRESHOLD)
    if (
        type(target) is not int
        or target <= 0
        or type(threshold) not in (int, float)
        or not 0 <= threshold <= 5
    ):
        raise ValueError("请检查导入工程的目标篇幅与分数门槛")
    premise = args.premise.strip() or saved.get("premise") or (seed.title if seed else "")
    cast = parse_characters(args.characters) if args.characters else saved.get("cast", "")
    hard = saved.get("requirements", "") if args.requirements is None else args.requirements
    genre = saved.get("genre", "自定义")
    if not all(isinstance(f, str) for f in (premise, cast, hard, genre)):
        raise ValueError("梗概、角色、硬要求和题材须为文本")
    low, high = round(target * 0.9), round(target * 1.1)
    if args.word_count is None:
        low, high = saved.get("low", low), saved.get("high", high)
    if type(low) is not int or type(high) is not int or not 0 < low <= high:
        raise ValueError("请检查导入工程的篇幅上下限")
    brief = dict(
        limit=limit,
        active_revision=active,
        whole_revision=whole,
        premise=premise,
        cast=cast,
        requirements=hard,
        genre=genre,
        target=target,
        low=low,
        high=high,
        threshold=threshold,
    )
    instruction = "。".join(
        s for s in (premise, hard, f"篇幅 {low}–{high} 字符", genre if genre != "自定义" else "") if s
    )
    if args.fast:
        print("快速模式 · 仅生成初稿")
        story = ensure_segment_ids(
            generate_story(premise=instruction, character_specs=cast, word_count=target)[0]
        )
        if trace:
            trace.record(
                AgentRole.WRITER, "generate_script_fast", f"word_count={target}", summarize_story(story)
            )
        return story, None
    print("已有剧本 · 评审与修订" if seed else "生成初稿 · 反馈评审与修订")
    result = run_loop(
        premise=instruction,
        character_specs=cast,
        hard_requirements=hard,
        quality_threshold=threshold,
        word_count=target,
        verbose=True,
        trace=trace,
        seed_story=seed,
        max_iterations=limit,
        active_revision=active,
        whole_revision=whole,
    )
    length = sum(len(row.text) for row in result.story.segments)
    if not low <= length <= high:
        result.passed = False
        result.stop_reason += f" · 当前篇幅 {length} 字符，超出 {low}–{high} 范围"
    print(
        f"保留稿判定分 {result.final_score:.3f} / 5　{'已达标' if result.passed else '待审稿'}"
        f"　{len(result.iterations)} 轮　{result.stop_reason}"
    )
    if args.review_out:
        write_json(args.review_out, review_project(result, brief))
        print("评审工程", args.review_out)
    return result.story, result.passed


def render_options(args, saved, story):
    voices = parse_voice_map(args.voice_map)
    explicit = read_json(args.plan) if args.plan else None
    if isinstance(explicit, dict):
        explicit = explicit.get("performance_plan", explicit.get("plan"))
    if args.plan and not isinstance(explicit, list):
        raise ValueError("--plan 需要逐句计划数组或带计划的清单")
    options = {}
    if args.breeze:
        options.update(
            breeze_url=args.breeze_url,
            breeze_voices=args.voices,
            breeze_scenes=read_json(args.scenes) if args.scenes else None,
            breeze_overrides=read_json(args.overrides) if args.overrides else None,
        )
    if args.from_json:
        source_wav = saved.get("output_path") or str(Path(args.from_json).with_suffix(".wav"))
        candidates = [saved]
        if not (args.neutral or args.plan or args.replan):
            for candidate in dict.fromkeys([args.output, source_wav]):
                path = Path(str(candidate) + ".manifest.json").expanduser()
                if path.is_file():
                    try:
                        old = read_json(path)
                    except (ValueError, OSError):
                        print("跳过无法读取的旧合成清单", path)
                        continue
                    if isinstance(old, dict) and old.get("story") == story.as_dict():
                        candidates.append(old)
        if args.breeze:
            if not (args.neutral or args.plan or args.replan):
                options["breeze_history"] = candidates
        else:
            for old in candidates:
                if old.get("backend") not in (None, args.tts_backend):
                    continue
                voices = {**(old.get("voice_map", old.get("voice_bindings")) or {}), **voices}
                # Doubao and MiniMax check their own run_id, including neutral vs
                # contextual mode. Only --plan can bypass that automatic lookup.
    return dict(voice_map=voices, performance_plan=explicit, **options)


def main(argv=None):
    args = parse_args(argv)
    trace = CollaborationTrace() if args.trace else None
    saved = read_json(args.from_json) if args.from_json else {}
    story, passed = prepare_story(args, saved, trace)
    if args.story_out:
        write_json(args.story_out, story.as_dict())
        print("剧本已保存", args.story_out)
    print(f"《{story.title}》　{len(story.characters)} 位角色　{len(story.segments)} 段")
    blocked = args.require_pass and passed is False
    if blocked:
        print("保留稿尚未达标，已按 --require-pass 停止。")
    if args.no_audio or blocked:
        if trace:
            trace.record(
                AgentRole.SYNTHESIS,
                "skip_rendering",
                summarize_story(story),
                "not released" if blocked else "--no-audio",
            )
    else:
        if passed is False:
            print("注意，当前保留稿尚未达标。需要阻止合成时请使用 --require-pass。")
        options = render_options(args, saved, story)
        result = _import_synthesize()(
            story=story,
            output_path=os.path.expanduser(args.output),
            verbose=True,
            force_cpu=args.cpu,
            tts_backend=args.tts_backend,
            trace=trace,
            use_emotion_arc=not args.neutral,
            resume=not args.no_resume,
            replan=args.replan,
            retry_failed=args.retry_failed,
            **options,
        )
        if trace:
            trace.record(
                AgentRole.SYNTHESIS,
                "render_audio",
                summarize_story(story),
                f"output={result.output_path}; rendered={result.rendered_count}/{result.total_count}",
                voice_bindings=result.voice_bindings,
            )
        print(f"整剧已保存 {result.output_path}　{result.duration_s:.2f} 秒")
        if result.manifest_path:
            print("合成清单", result.manifest_path)
    if trace:
        print("协作轨迹", trace.save(args.trace))
    return 3 if blocked else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, RuntimeError, PermissionError) as err:
        sys.exit(f"运行未完成 · {err}")
