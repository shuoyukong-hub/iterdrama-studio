"""Doubao TTS2.0 full-story rendering with explicit casting and durable checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from . import audition_backends as backend
from .minimax_tts import _atomic_json, _fingerprint


def checked_audio(audio, rate):
    audio = np.asarray(audio, dtype=np.float32)
    if rate != 32000 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError('豆包音频格式无效，要求非空、有限的 32 kHz 单声道音频')
    if float(np.max(np.abs(audio))) < 1e-5:
        raise ValueError('豆包返回静音')
    return audio


def write_wav(path, audio):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.wav', delete=False) as f:
        temp = Path(f.name)
    try:
        sf.write(temp, audio, 32000, subtype='PCM_16')
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        os.replace(temp, path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def join_segments(chunks, plan, records):
    full = []
    for i, chunk in enumerate(chunks):
        audio = chunk.copy()
        fade = min(160, len(audio)//2)
        if fade:
            audio[:fade] *= np.linspace(0, 1, fade)
            audio[-fade:] *= np.linspace(1, 0, fade)
        pause = 0.0
        if i < len(chunks)-1:
            pause = plan[i]['pause_after_s']
            if plan[i]['scene_id'] != plan[i+1]['scene_id']:
                pause = max(pause, .9)
            tail = np.flatnonzero(np.abs(chunk) > .001)
            head = np.flatnonzero(np.abs(chunks[i+1]) > .001)
            existing = ((len(chunk)-1-tail[-1]) if tail.size else len(chunk))/32000
            existing += (head[0] if head.size else len(chunks[i+1]))/32000
            pause = max(0, pause-existing)
        records[i]['inserted_samples'] = round(pause*32000)
        if "timing" in records[i] and i + 1 < len(chunks):
            records[i]["timing"]["actual_s"] = round(existing + pause, 5)
        records[i]['inserted_pause_after_s'] = round(pause, 4)
        full.append(audio)
        if pause:
            full.append(np.zeros(round(pause*32000), dtype=np.float32))
    return np.concatenate(full)


def synthesize_story_doubao(story, voice_map, output_path, *, use_emotion_arc=True,
                            performance_plan=None, resume=True, replan=False,
                            verbose=True, retry_failed=False):
    from audio_drama.generator import validate_story
    from emotion_arc.performance_plan import build_performance_plan, validate_plan
    errors = validate_story(story.as_dict())
    if errors:
        raise ValueError('; '.join(errors))
    speakers = {s.speaker if s.type == 'dialogue' else 'narrator' for s in story.segments}
    issues = backend.preflight('doubao', voice_map or {}, speakers)
    if issues:
        raise ValueError('; '.join(issues))
    voices = {s: voice_map[s] for s in sorted(speakers)}
    if any(v.startswith('S_') for v in voices.values()):
        raise ValueError('此入口固定 seed-tts-2.0，不能直接使用设计/克隆 S_ 音色')
    output = Path(output_path or 'doubao_story.wav').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(str(output)+'.segments')
    cache.mkdir(exist_ok=True)
    pending = Path(str(output)+'.pending.json')
    manifest = Path(str(output)+'.manifest.json')
    with Path(str(output)+'.lock').open('a') as lock:
        from dialogue.file_lock import exclusive
        exclusive(lock)
        identity = _fingerprint({'schema':1,'story':story.as_dict(),'voices':voices,
                                'contextual':use_emotion_arc,'resource':'seed-tts-2.0'})
        saved = None
        if resume:
            for path in (pending, manifest):
                if path.is_file():
                    candidate = json.loads(path.read_text(encoding='utf-8'))
                    if candidate.get('run_id') == identity:
                        saved = candidate
                        break
        if performance_plan is None and saved and not replan:
            performance_plan = saved['performance_plan']
        if performance_plan is None:
            performance_plan = build_performance_plan(story, voices, contextual=use_emotion_arc)
        plan = validate_plan(story, voices, performance_plan)
        # A plan change creates different request fingerprints and cannot reuse stale speech.
        previous = {r['cache_key']:r for r in (saved or {}).get('segment_records',[])}
        data = {'schema_version':1,'run_id':identity,'backend':'doubao','model':'seed-tts-2.0',
                'status':'pending','story':story.as_dict(),'voice_map':voices,
                'performance_plan':plan,'segment_records':[], 'manifest_path':str(manifest)}
        chunks, records = [], []
        # Keep the checkpoint intact until validation of a previous failed attempt.
        for row in plan:
            request = backend.compile_request(row, 'doubao', row['voice'], mode='directed' if use_emotion_arc else 'neutral')
            request['payload']['user'] = {'uid':'audio-drama'}
            key = _fingerprint(request)
            old = previous.get(key, {})
            wav = cache / (key+'.wav')
            meta = cache / (key+'.json')
            record = {**row,'cache_key':key,'wav':str(wav),'request':request,'status':'pending'}
            cached = False
            try:
                if resume and wav.exists() and meta.exists():
                    info = json.loads(meta.read_text())
                    if info.get('request') != request or info.get('sha256') != hashlib.sha256(wav.read_bytes()).hexdigest():
                        raise ValueError('缓存哈希/请求不匹配')
                    audio, rate = sf.read(wav,dtype='float32')
                    audio = checked_audio(audio, rate)
                    cached = True
                else:
                    if resume and old.get('status') in ('running','failed') and not retry_failed:
                        raise ValueError('之前请求失败或中断；请核对后显式指定 retry_failed')
                    record['status'] = 'running'
                    data['segment_records'] = records + [record]
                    _atomic_json(pending, data)
                    audio, rate = backend.synthesize(request)
                    audio = checked_audio(audio, rate)
                    digest = write_wav(wav,audio)
                    _atomic_json(meta, {'request':request,'sha256':digest})
                    # Join the exact saved PCM samples, also used on resume.
                    audio, rate = sf.read(wav, dtype='float32')
                record.update(status='complete',cached=cached,duration_s=round(len(audio)/32000,3),
                              sha256=hashlib.sha256(wav.read_bytes()).hexdigest())
                chunks.append(audio)
            except Exception as exc:
                # Provider bodies may echo credentials; save only type, not arbitrary messages.
                record.update(status='failed',error_type=type(exc).__name__)
                records.append(record)
                data.update(status='incomplete',segment_records=records)
                _atomic_json(pending,data)
                raise RuntimeError(f'豆包第 {row["index"]} 段失败；保留成功片段，未导出不完整成品。检查 {pending}') from None
            records.append(record)
            data['segment_records'] = records
            _atomic_json(pending,data)
            if verbose:
                print(f'[Doubao] {row["index"]}/{len(plan)} [{row["speaker"]}] complete'+(' cached' if cached else ''),flush=True)
        if len(chunks) != len(story.segments) or not chunks:
            raise RuntimeError('豆包片段覆盖不完整')
        combined = join_segments(chunks,plan,records)
        data.update(status='ready_to_publish',rendered=len(chunks),total=len(plan),sample_rate=32000,
                    duration_s=round(len(combined)/32000,3),output_path=str(output))
        _atomic_json(pending,data)
        digest = write_wav(output,combined)
        data.update(status='complete',audio_sha256=digest)
        _atomic_json(pending,data)
        _atomic_json(manifest,data)
        pending.unlink(missing_ok=True)
        return data
