# -*- coding: utf-8 -*-
"""MiniMax 海螺语音后端：逐句情绪合成 + 多角色音色 + 情绪弧线驱动。

本模块独立于 cosyvoice/index-tts，提供 synthesize_story_minimax()，
把整个 Story 合成一段音频（逐句调 MiniMax API 后拼接）。
"""
from __future__ import annotations

import hashlib
import io
import tempfile
from pathlib import Path
import json
import os
import sys
import time
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional, Tuple

import numpy as np



# 项目 7 种情绪 → MiniMax 8 种情绪字段
PROJECT_TO_MINIMAX_EMO = {
    "neutral": "calm",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "surprised": "surprised",
    "fearful": "fearful",
    "disgusted": "disgusted",
}

# 语速 → MiniMax speed（0.5~2）
RATE_TO_SPEED = {"slow": 0.85, "normal": 1.0, "fast": 1.18}

# 系统音色兜底（按性别）
DEFAULT_MALE = "male-qn-jingying"
DEFAULT_FEMALE = "female-chengshu"
DEFAULT_NARRATOR = "presenter_male"

MODEL = "speech-2.8-hd"
API_BASE = "https://api.minimaxi.com/v1/t2a_v2"


def _api_key() -> str:
    key = os.getenv("MINIMAX_API_KEY", "").strip()
    if not key:
        env = Path(__file__).resolve().parents[2] / ".env"
        if env.is_file():
            for line in env.read_text(encoding="utf-8").splitlines():
                name, sep, value = line.partition("=")
                if sep and name.strip() == "MINIMAX_API_KEY":
                    key = value.strip().strip("\"'")
                    break
    if not key:
        raise RuntimeError("请配置 MINIMAX_API_KEY（环境变量或项目 .env）")
    return key


def _call_t2a(body: bytes, timeout: float) -> dict:
    """调用 T2A，遇到限流(1002)/超时自动退避重试。"""
    req = urllib.request.Request(
        API_BASE, data=body,
        headers={"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"},
    )
    last_exc: Exception = RuntimeError("no attempt")
    for attempt in range(4):
        try:
            obj = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            code = obj.get("base_resp", {}).get("status_code", -1)
            if code == 1002:  # rate limit
                last_exc = RuntimeError("rate limit exceeded")
                time.sleep(4 * (attempt + 1))
                continue
            if code != 0:
                raise RuntimeError(f"MiniMax status={code}: {obj.get('base_resp', {}).get('status_msg')}")
            return obj
        except urllib.error.HTTPError as exc:
            last_exc = RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:120]}")
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"MiniMax 调用失败(重试 4 次): {last_exc}")


def synthesize_minimax_line(
    text: str,
    voice_id: str,
    *,
    emotion: str = "calm",
    intensity: float = 0.5,
    speech_rate: str = "normal",
    timeout: float = 60.0,
    speed: Optional[float] = None,
    action: str = "",
    pauses=None,
    action_offset=None,
    auto_emotion: bool = False,
) -> Tuple[np.ndarray, int]:
    """单句合成：返回 (audio_float32, sample_rate)。"""
    import soundfile as sf

    payload = build_minimax_request(text, voice_id, emotion=emotion,
        speed=speed if speed is not None else RATE_TO_SPEED.get(speech_rate, 1.0),
        action=action, pauses=pauses, action_offset=action_offset, auto_emotion=auto_emotion)
    return synthesize_minimax_request(payload, timeout=timeout)


def build_minimax_request(text, voice_id, *, emotion='neutral', speed=1.0,
                          action='', pauses=None, action_offset=None, auto_emotion=False):
    """The canonical payload is also used for audit records and cache keys."""
    mm_emotion = PROJECT_TO_MINIMAX_EMO.get(emotion, "calm")
    from emotion_arc.performance_plan import number, ACTIONS
    speed = number(speed, .5, 2, "speed")
    speed = max(.9, min(1.1, speed))
    vol = 1.0
    if action not in ACTIONS:
        raise ValueError("Unsupported performance action")
    from emotion_arc.acting import minimax_text
    text = minimax_text(dict(text=text, action=action, pauses=pauses or [],
                            action_offset=len(text) if action_offset is None else action_offset))
    payload = {
        "model": MODEL,
        "text": text,
        "stream": False,
        "voice_setting": {
            "voice_id": voice_id,
            "speed": round(speed, 3),
            "vol": round(vol, 2),
            "pitch": 0,
            "emotion": mm_emotion,
        },
        "audio_setting": {"sample_rate": 32000, "format": "mp3", "channel": 1},
    }
    if auto_emotion:
        payload['voice_setting'].pop('emotion')
    return payload


def synthesize_minimax_request(payload, *, timeout=60.0):
    import soundfile as sf
    obj = _call_t2a(json.dumps(payload, ensure_ascii=False).encode(), timeout)
    raw = bytes.fromhex(obj["data"]["audio"])

    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sr)


def _voice_for(speaker: str, story, voice_map: Optional[Dict[str, str]]) -> str:
    if voice_map and speaker in voice_map:
        return voice_map[speaker]
    if speaker == "narrator":
        return voice_map.get("narrator", DEFAULT_NARRATOR) if voice_map else DEFAULT_NARRATOR
    for c in story.characters:
        if c.name == speaker:
            g = (getattr(c, "gender", "") or "").lower()
            if g in ("male", "男", "m"):
                return DEFAULT_MALE
            if g in ("female", "女", "f"):
                return DEFAULT_FEMALE
            break
    return DEFAULT_MALE


def _scene_start_indices(story) -> set:
    """从 story.story_core.scenes 提取每个场景的起始片段编号（1-based）。

    若 story_core 缺失或没有 scenes，返回空集合（退化为仅按说话人分档）。
    """
    starts: set = set()
    core = getattr(story, "story_core", None) or {}
    if not isinstance(core, dict):
        return starts
    scenes = core.get("scenes", [])
    if not isinstance(scenes, list):
        return starts
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        s = sc.get("segment_start")
        if isinstance(s, int) and s >= 1:
            starts.add(s)
    return starts


def _gap_for(
    prev_meta: Dict[str, Any],
    curr_meta: Dict[str, Any],
    scene_starts: set,
    base: float,
    speaker_gap: float,
    scene_gap: float,
) -> float:
    """两句之间的停顿时长：换场景 > 换说话人 > 同说话人连续。"""
    if curr_meta["index"] in scene_starts:
        return scene_gap
    if prev_meta["speaker"] != curr_meta["speaker"]:
        return speaker_gap
    return base


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def synthesize_story_minimax(
    story, voice_map=None, output_path=None, *, emotion_arc=None,
    use_emotion_arc=True, gap_seconds=.25, speaker_gap=.35, scene_gap=.9,
    verbose=True, performance_plan=None, resume=True, replan=False,
):
    """Plan → checkpoint → cached line synthesis → complete WAV + actual manifest.

    use_emotion_arc=True now selects context-aware actor planning. An explicitly
    supplied arc is a global hint. A saved plan takes priority and costs no LLM call.
    Failed lines never produce a partial final WAV; rerunning resumes cached lines.
    """
    import soundfile as sf
    from emotion_arc.performance_plan import build_performance_plan, validate_plan
    from audio_drama.generator import validate_story
    errors = validate_story(story.as_dict())
    if errors:
        raise ValueError("; ".join(errors))
    for value in (gap_seconds, speaker_gap, scene_gap):
        if not np.isfinite(value) or value < 0:
            raise ValueError("停顿必须是非负有限数值")
    speakers = {s.speaker if s.type == "dialogue" else "narrator" for s in story.segments}
    voices = dict(voice_map or {})
    if "narrator" in speakers:
        voices.setdefault("narrator", DEFAULT_NARRATOR)
    missing = [name for name in speakers if not isinstance(voices.get(name), str) or not voices[name].strip()]
    if missing:
        raise ValueError(f"请显式绑定每个角色的 voice_id，缺失: {sorted(missing)}")
    voices = {name: voices[name] for name in sorted(speakers)}
    if len(set(voices.values())) != len(voices):
        raise ValueError("不同角色（含旁白）必须绑定不同 voice_id，避免角色混声")

    output = Path(output_path or "minimax_story.wav").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = output.with_suffix(output.suffix + ".segments")
    cache.mkdir(exist_ok=True)
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    pending = output.with_suffix(output.suffix + ".pending.json")
    arc = None
    if emotion_arc is not None:
        from emotion_arc.arc_predictor import EmotionArc
        arc = EmotionArc.from_dict(emotion_arc) if isinstance(emotion_arc, dict) else emotion_arc
    arc_data = arc.as_dict() if arc else None
    run_id = _fingerprint({"schema":3,"story":story.as_dict(),"voices":voices,"model":MODEL,
                           "contextual":use_emotion_arc,"arc":arc_data,
                           "gaps":[gap_seconds,speaker_gap,scene_gap]})
    if performance_plan is None and resume and not replan:
        for path in (pending, manifest):
            if path.is_file():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved.get("run_id") == run_id:
                    performance_plan = saved["performance_plan"]
                    break
    if performance_plan is None:
        performance_plan = build_performance_plan(story, voices, contextual=use_emotion_arc, arc=arc)
    plan = validate_plan(story, voices, performance_plan)
    data = {"schema_version":2,"run_id":run_id,"status":"pending","model":MODEL,
            "story":story.as_dict(),"voice_map":voices,"performance_plan":plan,
            "arc_summary":arc.summary if arc else "逐角色上下文演绎" if use_emotion_arc else "稳定中性基线",
            "emotion_arc":arc_data,"segment_records":[]}
    _atomic_json(pending, data)
    chunks, records, sr = [], [], None
    for row in plan:
        # The cache key includes every effective request parameter and the endpoint.
        request = build_minimax_request(row['text'], row['voice'], emotion=row['emotion'],
            speed=row['speed'], action=row['action'], pauses=row.get('pauses'), action_offset=row.get('action_offset'))
        key = _fingerprint({"api":API_BASE,"request":request})
        wav = cache / (key + ".wav")
        record = {**row,"cache_key":key,"wav":str(wav),"request":request,
                  "unsupported_controls": [k for k in ('intention','delivery','emphasis') if row.get(k)]}
        try:
            cached = resume and wav.is_file()
            if cached:
                try:
                    audio, rate = sf.read(wav, dtype="float32")
                    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or rate != 32000:
                        cached = False
                except (RuntimeError, OSError):
                    cached = False
            if not cached:
                audio, rate = synthesize_minimax_line(row["text"], row["voice"],
                    emotion=row["emotion"], intensity=row["intensity"], speed=row["speed"], action=row["action"],
                    pauses=row.get('pauses'), action_offset=row.get('action_offset'))
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
                raise ValueError("TTS 返回空音频或无效采样")
            if rate != 32000 or (sr is not None and rate != sr):
                raise ValueError(f"采样率不一致: {rate}, expected 32000")
            sr = rate
            if not cached:
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".wav", delete=False) as f:
                    tmp = Path(f.name)
                try:
                    sf.write(tmp, audio, sr, subtype="FLOAT")
                    os.replace(tmp, wav)
                finally:
                    tmp.unlink(missing_ok=True)
            chunks.append(audio)
            record.update(status="complete", cached=cached, duration_s=round(len(audio)/sr,3),
                          api_emotion=PROJECT_TO_MINIMAX_EMO[row["emotion"]],
                          speech_rate="slow" if row["speed"] < .97 else "fast" if row["speed"] > 1.03 else "normal")
        except Exception as exc:
            record.update(status="failed", reason=str(exc))
        records.append(record)
        data["segment_records"] = records
        _atomic_json(pending, data)
        if verbose:
            print(f"  seg {row['index']:03d} [{row['speaker']}] {record['status']}")
    failed = [r["index"] for r in records if r["status"] != "complete"]
    if failed or not chunks or sr is None:
        data["status"] = "incomplete"
        _atomic_json(pending, data)
        raise RuntimeError(f"合成未完成，失败片段 {failed}；未替换成品。修复后重跑可续传：{pending}")

    full = []
    for i, audio in enumerate(chunks):
        # A short fade avoids join clicks without normalizing away acting dynamics.
        audio = audio.copy()
        fade = min(int(sr*.005),len(audio)//2)
        if fade:
            audio[:fade] *= np.linspace(0,1,fade)
            audio[-fade:] *= np.linspace(1,0,fade)
        pause = 0.0
        if i < len(chunks)-1:
            curr, nxt = plan[i],plan[i+1]
            pause = curr["pause_after_s"]
            if curr["scene_id"] != nxt["scene_id"]:
                pause = max(pause,scene_gap)
            # Count silence already present at the two boundaries.
            tail = np.flatnonzero(np.abs(chunks[i]) > .001)
            head = np.flatnonzero(np.abs(chunks[i+1]) > .001)
            existing = ((len(chunks[i])-1-tail[-1]) if tail.size else len(chunks[i]))/sr
            existing += (head[0] if head.size else len(chunks[i+1]))/sr
            pause = max(0,pause-existing)
        records[i]["inserted_pause_after_s"] = round(pause,4)
        full.append(audio)
        if pause:
            full.append(np.zeros(round(pause*sr),dtype=np.float32))
    audio_out = np.concatenate(full)
    with tempfile.NamedTemporaryFile(dir=output.parent,suffix=".wav",delete=False) as f:
        temp = Path(f.name)
    try:
        sf.write(temp,audio_out,sr)
        audio_hash = hashlib.sha256(temp.read_bytes()).hexdigest()
        data.update(status="complete",output_path=str(output),sample_rate=sr,
                    duration_s=round(len(audio_out)/sr,3),rendered=len(chunks),total=len(plan),
                    audio_sha256=audio_hash,manifest_path=str(manifest))
        # Keep a recovery checkpoint across the two-file publication boundary.
        _atomic_json(pending,data)
        os.replace(temp,output)
        _atomic_json(manifest,data)
        pending.unlink(missing_ok=True)
    finally:
        temp.unlink(missing_ok=True)
    return data
