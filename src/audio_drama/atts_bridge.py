"""
ATTS Bridge — 把结构化片段送往选定的语音合成后端。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import soundfile as sf
except ImportError:
    sf = None

from emotion_arc.arc_driver import build_semantic_from_arc
from .generator import Story, Segment, CharacterSpec
from .voice_binder import bind_voices, load_registry, check_voice_map
from .config import Config
from .agents import AgentRole, CollaborationTrace, summarize_story
Config.ensure_import_paths()

@dataclass
class SynthesisResult:
    output_path: str
    sample_rate: int
    duration_s: float
    rendered_count: int
    total_count: int
    skipped: List[Dict[str, Any]]
    voice_bindings: Dict[str, str]
    semantic_results: List[Optional[Dict[str, Any]]]
    eval_summary: Dict[str, Any] = field(default_factory=dict)
    segment_records: List[Dict[str, Any]] = field(default_factory=list)
    manifest_path: str = ""
    performance_plan: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "sample_rate": self.sample_rate,
            "duration_s": self.duration_s,
            "rendered_count": self.rendered_count,
            "total_count": self.total_count,
            "skipped_count": len(self.skipped),
            "skipped": self.skipped,
            "voice_bindings": self.voice_bindings,
            "manifest_path": self.manifest_path,
            "segment_records": self.segment_records,
            "performance_plan": self.performance_plan,
        }

TARGET_RMS = 0.06
NARRATION_GAIN_DB = -1.5

def _normalize_loudness(audio, is_narration=False):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-5:
        return audio
    gain = TARGET_RMS / rms
    if is_narration:
        gain *= 10 ** (NARRATION_GAIN_DB / 20)
    gain = min(gain, 4.0)
    out = audio * gain
    peak = np.max(np.abs(out))
    if peak > 0.97:
        out *= 0.97 / peak
    return out


def _recorded_bank(registry, folder):
    found = {}
    for key, item in registry.items():
        raw = item.get("ref_audio")
        if not isinstance(raw, str) or not raw.strip():
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = folder / path
        if path.is_file():
            found[key] = str(path.resolve())
    return found


def _feature_bank(registry, features, explicit=False):
    """Match the legacy SSB0123 spelling to aishell3_ssb0123 before scoring."""
    aligned = {}
    for key, row in features.items():
        target = key
        if key not in registry and key.upper().startswith("SSB") and key[3:].isdigit():
            target = "aishell3_" + key.lower()
        if target not in registry:
            if explicit:
                raise ValueError(f"特征表音色 {key} 不在基础音色表中，请核对两份表的编号")
            continue
        if target not in aligned or target == key:
            aligned[target] = row
    return aligned


def _legacy_cast(story, registry, voice_map, mode, skip_matching, use_llm):
    from emotion_arc.voice_binder_v2 import bind_voices_v2, load_registry_v2

    check_voice_map(voice_map, registry)
    references = _recorded_bank(registry, Path(Config().SPEAKER_REGISTRY_PATH).parent)
    # Metadata-only banks can still produce a casting plan. Rendering checks every
    # speaking role before loading a synthesis model and never borrows a default WAV.
    available = {k: registry[k] for k in references} if references else registry
    assigned = voice_map or {}
    for name, key in assigned.items():
        if key not in available:
            raise FileNotFoundError(f"{name} 指定的音色 {key} 缺少参考录音")
    spoken = {s.speaker for s in story.segments if s.type == "dialogue"}
    actors = [c for c in story.characters if c.name in spoken]
    if skip_matching:
        first = next(iter(available))
        return {**{name: first for name in [*sorted(spoken), "narrator"]}, **assigned}, references

    explicit = bool(os.environ.get("SPEAKER_REGISTRY_V2_PATH", "").strip())
    features = _feature_bank(registry, load_registry_v2(), explicit)
    matched = {k: v for k, v in features.items() if k in available}
    if explicit and not matched:
        raise ValueError("指定特征表没有对应的可用参考录音，请核对两份表的音色编号和文件")
    structured = explicit or any(v.get("style") or v.get("acoustic") for v in matched.values())
    if structured:
        # A user's valid manual choice need not have its own feature vector.
        for key in assigned.values():
            matched.setdefault(key, available[key])
        bindings = bind_voices_v2(actors, voice_map=assigned, match_mode=mode, registry=matched)
    else:
        bindings = bind_voices(actors, voice_map=assigned, use_llm=bool(references) and use_llm,
                               registry=available)
    return bindings, references


def _checked_references(story, bindings, references, registry):
    cache, missing = {}, []
    for seg in story.segments:
        name = seg.speaker if seg.type == "dialogue" else "narrator"
        key = bindings.get(name)
        if key not in references:
            missing.append(f"{name}（{key or '未选声'}）")
        else:
            cache[name] = (references[key], registry[key].get("transcript", ""))
    if missing:
        raise FileNotFoundError("请为以下角色补齐参考录音：" + "、".join(dict.fromkeys(missing)))
    return cache


def synthesize_story(
    story: Story,
    voice_map: Optional[Dict[str, str]] = None,
    output_path: Optional[str] = None,
    *,
    verbose: bool = True,
    use_llm_binding: bool = True,
    force_cpu: bool = False,
    skip_prosody: bool = False,
    skip_instruct: bool = False,
    skip_semantic: bool = False,
    skip_speaker_match: bool = False,
    use_emotion_arc: bool = False,
    use_disfluency: bool = False,
    voice_match_mode: str = "intelligent",
    tts_backend: Optional[str] = None,
    breeze_url: Optional[str] = None,
    breeze_voices: Optional[str] = None,
    breeze_overrides: Optional[Dict[str, Any]] = None,
    breeze_scenes: Optional[Dict[str, Any]] = None,
    breeze_history=(),
    emotion_arc: Optional[Dict[str, Any]] = None,
    enable_evaluator: bool = False,
    evaluator_log_path: Optional[str] = None,
    segment_dir: Optional[str] = None,
    trace: Optional[CollaborationTrace] = None,
    performance_plan: Optional[List[Dict[str, Any]]] = None,
    resume: bool = True,
    replan: bool = False,
    retry_failed: bool = False,
) -> SynthesisResult:
    cfg = Config()
    if output_path is None:
        output_path = cfg.DEFAULT_OUTPUT

    tts_backend = (tts_backend or cfg.TTS_BACKEND).lower()
    if tts_backend in ("breeze", "breezetts", "breeze_tts2"):
        from .breeze_render import synthesize_story as breeze_render
        return breeze_render(story, bank_path=breeze_voices or cfg.BREEZE_VOICES,
            voice_map=voice_map, output_path=output_path, base_url=breeze_url or cfg.BREEZE_URL,
            planning="contextual" if use_emotion_arc else "neutral", emotion_arc=emotion_arc,
            performance_plan=None if replan else performance_plan, overrides=breeze_overrides,
            scene_overrides=breeze_scenes, history=() if replan else breeze_history,
            resume=resume, verbose=verbose)
    if tts_backend not in {"doubao", "minimax", "indextts", "indextts25", "cosyvoice"}:
        raise ValueError(f"Unknown TTS backend: {tts_backend}")
    if tts_backend == "doubao":
        from dialogue.doubao_tts import synthesize_story_doubao
        result = synthesize_story_doubao(story, voice_map, output_path,
            use_emotion_arc=use_emotion_arc, verbose=verbose, performance_plan=performance_plan,
            resume=resume, replan=replan, retry_failed=retry_failed)
        return SynthesisResult(output_path=result["output_path"], sample_rate=result["sample_rate"],
            duration_s=result["duration_s"], rendered_count=result["rendered"], total_count=result["total"],
            skipped=[], voice_bindings=result["voice_map"], semantic_results=result["performance_plan"],
            segment_records=result["segment_records"], manifest_path=result["manifest_path"],
            performance_plan=result["performance_plan"])
    if tts_backend == "minimax":
        from dialogue.minimax_tts import synthesize_story_minimax
        result = synthesize_story_minimax(story, voice_map, output_path,
            use_emotion_arc=use_emotion_arc, emotion_arc=emotion_arc,
            verbose=verbose, performance_plan=performance_plan, resume=resume, replan=replan)
        return SynthesisResult(output_path=result["output_path"], sample_rate=result["sample_rate"],
            duration_s=result["duration_s"], rendered_count=result["rendered"], total_count=result["total"],
            skipped=[], voice_bindings=result["voice_map"], semantic_results=result["performance_plan"],
            segment_records=result["segment_records"], manifest_path=result["manifest_path"],
            performance_plan=result["performance_plan"])

    from dialogue import Dialogue_Parser as dp
    from dialogue.Dialogue_Parser import (
        ParsedSegment,
        SemanticAnalysisResult,
        generate_semantic_analysis,
        resolve_registry_entry,
        decide_pause_ms,
        make_silence,
    )
    HAS_EVALUATOR = False
    try:
        from emotion_arc.audio_evaluator import AudioEvaluator
        from emotion_arc.voice_binder_v2 import character_to_target_vector as _char_to_vec
        HAS_EVALUATOR = True
    except ImportError:
        pass
    
    

    registry = load_registry()

    if verbose:
        print("[Bridge] 角色 → 音色绑定...")

    voice_bindings, references = _legacy_cast(
        story, registry, voice_map, voice_match_mode, skip_speaker_match, use_llm_binding,
    )

    if verbose:
        for name, voice in voice_bindings.items():
            print(f"  {name} → {voice}")

    if trace:
        trace.record(
            AgentRole.CASTING,
            "bind_character_voices",
            summarize_story(story),
            f"bindings={len(voice_bindings)}; mode={voice_match_mode}",
            voice_bindings=voice_bindings,
            skip_speaker_match=skip_speaker_match,
        )

    evaluator = None
    eval_target_vectors: Dict[str, Dict[str, float]] = {}
    if enable_evaluator and HAS_EVALUATOR:
        evaluator = AudioEvaluator(verbose=verbose)
        from emotion_arc.voice_binder_v2 import load_registry_v2
        reg_v2_eval = load_registry_v2()
        for char in story.characters:
            try:
                tv = _char_to_vec(char, reg_v2_eval)
                eval_target_vectors[char.name] = tv
            except Exception:
                eval_target_vectors[char.name] = {
                    "age_group": 3, "energy": 3,
                    "pitch": 3, "speech_rate": 3,
                }
        eval_target_vectors["narrator"] = eval_target_vectors.get(
            "narrator",
            {"age_group": 3, "energy": 3, "pitch": 3, "speech_rate": 3},
        )
        if verbose:
            print(f"  [evaluator] 已启用，{len(eval_target_vectors)} 个角色目标向量")

    ref_cache = _checked_references(story, voice_bindings, references, registry)

    if verbose:
        print(f"[Bridge] 加载 TTS 后端: {tts_backend}")

    t0 = time.time()
    if tts_backend in ("indextts", "indextts25"):
        from dialogue.indextts_tts import load_indextts_model, synthesize_with_emotion
        if verbose:
            print(f"  模型目录: {cfg.INDEX_TTS_DIR}")
        cosyvoice = load_indextts_model()
        cosyvoice_backend = False
    else:
        try:
            from dialogue.cosyvoice_tts import (
                load_cosyvoice_model,
                build_cosyvoice_instruct,
                synthesize_with_prosody,
                synthesize_zero_shot,
            )
        except ImportError:
            raise ImportError(
                "无法导入 cosyvoice_tts。请确认 CosyVoice 已正确安装。"
            )
        cosyvoice = load_cosyvoice_model()
        cosyvoice_backend = True
    if verbose:
        print(f"  模型加载完成 ({time.time() - t0:.1f}s)")

    if verbose:
        print(f"[Bridge] 合成 {len(story.segments)} 个片段...")

    combined_chunks: List[np.ndarray] = []
    final_sr: Optional[int] = None
    rendered_count = 0
    skipped: List[Dict[str, Any]] = []
    semantic_results: List[Optional[Dict[str, Any]]] = []
    segment_records: List[Dict[str, Any]] = []
    if segment_dir:
        os.makedirs(segment_dir, exist_ok=True)
    prev_segment: Optional[ParsedSegment] = None
    prev_emotion: str = "neutral"
    prev_intensity: float = 0.3
    pause_rng: random.Random = random.Random(42)

    arc_params: Optional[List[Tuple[str, float, str]]] = None
    if use_emotion_arc or emotion_arc:
        if verbose:
            print("[Bridge] 构建全故事情绪弧线...")
        try:
            full_text = "\n".join(f"[{seg.type}/{seg.speaker}] {seg.text}" for seg in story.segments if seg.text)
            from emotion_arc.arc_predictor import predict_emotion_arc, EmotionArc
            from emotion_arc.arc_driver import drive_segments_with_arc

            if emotion_arc:
                arc = (
                    EmotionArc.from_dict(emotion_arc)
                    if isinstance(emotion_arc, dict)
                    else emotion_arc
                )
                if verbose:
                    print("  使用调用方注入的情绪弧线（跳过 LLM 预测）")
            else:
                arc = predict_emotion_arc(full_text, title=story.title)
            arc_params = drive_segments_with_arc(arc, [len(s.text or "") for s in story.segments])
            if verbose:
                print(f"  弧线: {arc.summary}")
                print(f"  采样点: {len(arc.arc_points)}")
            if trace:
                trace.record(
                    AgentRole.EMOTION_PLANNER,
                    "predict_global_emotion_arc",
                    f"title={story.title}; segments={len(story.segments)}",
                    f"summary={arc.summary}; arc_points={len(arc.arc_points)}",
                    arc=arc.as_dict(),
                )
        except Exception as exc:
            if verbose:
                print(f"  [warn] 情绪弧线预测失败: {exc}，回退到逐句语义分析")
            if trace:
                trace.record(
                    AgentRole.EMOTION_PLANNER,
                    "fallback_segment_semantics",
                    f"title={story.title}; segments={len(story.segments)}",
                    "global emotion arc failed; using per-segment semantic analysis",
                    error=str(exc),
                )
            arc_params = None
    elif trace:
        trace.record(
            AgentRole.EMOTION_PLANNER,
            "use_segment_semantics",
            f"title={story.title}; segments={len(story.segments)}",
            "global emotion arc disabled; using per-segment semantic analysis",
        )

    # 仅在没有弧线（需要逐句语义分析）时才需要 LLM 客户端；无 API key 时降级为 neutral
    if arc_params is None:
        try:
            model, tokenizer = dp.load_model_and_tokenizer()
        except Exception as exc:
            model, tokenizer = None, None
            if verbose:
                print(f"  [warn] LLM 客户端不可用（{exc}）；逐句语义分析将退化为默认 neutral")
    else:
        model, tokenizer = None, None

    disfluency_tags: Optional[List[Optional[str]]] = None
    if use_disfluency:
        if verbose:
            print("[Bridge] 注入自然语气词...")
        try:
            from emotion_arc.disfluency_injector import inject_disfluencies, get_segment_types
            seg_types = get_segment_types(story.segments)
            # arc_params 为 None 时 inject_disfluencies 内部退化为全 neutral
            disfluency_tags = inject_disfluencies(arc_params, seg_types)
            filled = sum(1 for t in disfluency_tags if t)
            if verbose:
                print(f"  注入 {filled} 处语气词")
        except Exception as exc:
            if verbose:
                print(f"  [warn] 语气词注入失败: {exc}")
            disfluency_tags = None

    for index, seg in enumerate(story.segments, start=1):
        if not seg.text or not seg.text.strip():
            skipped.append({"index": index, "reason": "empty_text"})
            semantic_results.append(None)
            continue

        speaker_key = seg.speaker if seg.type == "dialogue" else "narrator"

        prev_text = story.segments[index - 2].text if index > 1 else ""
        next_text = story.segments[index].text if index < len(story.segments) else ""

        is_narration = seg.type == "narration"

        semantic = None
        if arc_params is not None:
            emo, intens, rate = arc_params[index - 1]
            emotion = emo
            intensity = intens
            speech_rate = rate
            semantic = SemanticAnalysisResult(
                emotion=emo,
                emotion_intensity=intens,
                speech_rate=rate,
                tone=build_semantic_from_arc(emo, intens, rate)["tone"],
                context_note=f"Arc-driven: {emo} @ {intens:.2f}",
            )
            semantic_results.append(semantic.as_dict())
        elif skip_semantic:
            emotion = "neutral"
            intensity = 0.3
            speech_rate = "normal"
            semantic = None
            semantic_results.append(None)
        else:
            try:
                semantic, sem_think, sem_content = generate_semantic_analysis(
                    model=model,
                    tokenizer=tokenizer,
                    segment_type=seg.type,
                    speaker=speaker_key,
                    text=seg.text,
                    previous_context=prev_text[:80] if prev_text else "（无）",
                    next_context=next_text[:80] if next_text else "（无）",
                    max_new_tokens=512,
                    enable_thinking=True,
                )
                emotion = semantic.emotion
                intensity = semantic.emotion_intensity
                speech_rate = semantic.speech_rate
                semantic_results.append(semantic.as_dict())
            except Exception as exc:
                if verbose:
                    print(f"  [warn] 片段 {index} 语义分析失败: {exc}，使用默认")
                emotion = "neutral"
                intensity = 0.3
                speech_rate = "normal"
                semantic_results.append(None)

        # 旁白情绪衰减
        if is_narration:
            emotion, intensity, speech_rate = "neutral", 0.25, "normal"

        if not cosyvoice_backend:
            # IndexTTS-2.5 情绪走 emo_vector，无需 instruct 文本
            instruct = ""
        elif skip_instruct:
            instruct = "<|endofprompt|>"
        else:
            instruct = build_cosyvoice_instruct(
                emotion=emotion,
                intensity=intensity,
                speech_rate=speech_rate,
                is_narration=is_narration,
                include_speech_rate=False,
            )

        tts_text = seg.text
        if disfluency_tags is not None and index - 1 < len(disfluency_tags):
            filler_text = disfluency_tags[index - 1]
            if filler_text:
                from emotion_arc.disfluency_injector import insert_filler
                tts_text = insert_filler(tts_text, filler_text, random.Random(seg.speaker + str(index)))
                if verbose and index <= 3:
                    print(f"  [filler] seg {index}: {filler_text[:20]}...")

        ref_audio, ref_text = ref_cache[speaker_key]
        if not os.path.isfile(ref_audio):
            raise FileNotFoundError(f"{speaker_key} 的参考录音已移除，请重新选声")

        try:
            if not cosyvoice_backend:
                audio, sr = synthesize_with_emotion(
                    model=cosyvoice,
                    text=tts_text,
                    ref_audio=ref_audio,
                    emotion=emotion,
                    intensity=intensity,
                    speech_rate=speech_rate,
                )
                prosody_applied = []
            elif tts_backend == "indextts":
                audio, sr, prosody_applied = synthesize_zero_shot(
                    model=cosyvoice,
                    text=tts_text,
                    ref_audio=ref_audio,
                )
                prosody_applied = []
            else:
                audio, sr, prosody_applied = synthesize_with_prosody(
                    model=cosyvoice,
                    text=tts_text,
                    ref_audio=ref_audio,
                    instruct=instruct,
                    semantic=semantic,
                    enable_prosody=not skip_prosody,
                    enable_instruct=not skip_instruct,
                    skip_semantic=skip_semantic,
                )
        except Exception as exc:
            skipped.append({
                "index": index,
                "reason": "tts_failed",
                "error": str(exc),
                "speaker": speaker_key,
            })
            if verbose:
                print(f"  [warn] 片段 {index} TTS 合成失败: {exc}")
            continue

        if not np.asarray(audio).size or not np.isfinite(audio).all():
            skipped.append({"index": index, "reason": "invalid_audio"})
            continue
        if final_sr is None:
            final_sr = sr
        elif sr != final_sr:
            skipped.append({
                "index": index,
                "reason": "sr_mismatch",
                "current_sr": sr,
                "expected_sr": final_sr,
            })
            continue

        dp_seg = ParsedSegment(type=seg.type, speaker=speaker_key, text=seg.text)
        pause_ms = decide_pause_ms(prev_segment, dp_seg,
                                   prev_emotion=prev_emotion, prev_intensity=prev_intensity,
                                   rng=pause_rng)
        if pause_ms > 0 and final_sr:
            silence = make_silence(pause_ms, final_sr)
            if silence.size > 0:
                combined_chunks.append(silence)

        # 每段头尾做 10ms 渐入渐出消爆音
        if final_sr:
            fade_n = min(int(10 * final_sr / 1000), len(audio) // 2)
            if fade_n > 0:
                audio[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
                audio[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        audio = _normalize_loudness(audio, is_narration=seg.type == "narration")

        segment_path = None
        if segment_dir:
            if sf is None:
                raise ImportError("soundfile 未安装，无法保存分段音频。请运行: pip install soundfile")
            segment_path = os.path.join(segment_dir, f"seg_{index:03d}.wav")
            sf.write(segment_path, audio, final_sr)

        segment_records.append({
            "index": index,
            "type": seg.type,
            "speaker": speaker_key,
            "text": seg.text,
            "wav": segment_path,
            "emotion": emotion,
            "intensity": intensity,
            "speech_rate": speech_rate,
            "pause_ms_before": pause_ms,
            "duration_s": round(len(audio) / final_sr, 3) if final_sr else None,
        })

        combined_chunks.append(audio)
        rendered_count += 1
        prev_segment = dp_seg
        prev_emotion = emotion
        prev_intensity = intensity

        if evaluator is not None:
            tv = eval_target_vectors.get(speaker_key, eval_target_vectors["narrator"])
            char_profile = {
                "name": speaker_key,
                "age_group": int(tv.get("age_group", 3)),
                "personality": "",
            }
            evaluator.evaluate(
                audio, sr, index, speaker_key,
                char_profile, tv, voice_bindings,
                text_preview=seg.text,
            )

        if verbose and (index % 5 == 0 or index == len(story.segments)):
            prosody_info = f", prosody={prosody_applied}" if prosody_applied else ""
            print(
                f"  进度: {index}/{len(story.segments)} "
                f"(emotion={emotion}, intensity={intensity:.1f}, rate={speech_rate}{prosody_info})"
            )

    expected_count = sum(bool(seg.text and seg.text.strip()) for seg in story.segments)
    if rendered_count != expected_count:
        raise RuntimeError(f"合成不完整: {rendered_count}/{expected_count}；未导出正式音频。失败: {skipped}")
    if not combined_chunks or final_sr is None:
        raise RuntimeError("没有片段被合成，无法导出音频。检查 CosyVoice 模型和 ref_audio 路径。")

    full_audio = np.concatenate(combined_chunks)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    if sf is None:
        raise ImportError("soundfile 未安装，无法保存音频。请运行: pip install soundfile")
    sf.write(output_path, full_audio, final_sr)

    duration = len(full_audio) / final_sr

    if verbose:
        print(f"\n{'=' * 50}")
        print("[OK] 合成完成")
        print(f"  输出: {output_path}")
        print(f"  时长: {int(duration // 60)}分{int(duration % 60)}秒")
        print(f"  片段: {rendered_count}/{len(story.segments)}")
        if skipped:
            print(f"  跳过: {len(skipped)}")

    eval_summary = {}
    if evaluator is not None:
        eval_summary = evaluator.summary()
        if verbose:
            print(f"\n[Evaluator] 总结:")
            for k, v in eval_summary.items():
                print(f"  {k}: {v}")
        log_path = evaluator_log_path
        if not log_path:
            log_path = output_path.replace(".wav", "_eval.json")
        evaluator.save_log(log_path)

    return SynthesisResult(
        output_path=output_path,
        sample_rate=final_sr,
        duration_s=duration,
        rendered_count=rendered_count,
        total_count=len(story.segments),
        skipped=skipped,
        voice_bindings=voice_bindings,
        semantic_results=semantic_results,
        eval_summary=eval_summary,
        segment_records=segment_records,
    )
