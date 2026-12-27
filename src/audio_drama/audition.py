"""Persistent multi-backend auditions, human selections and complete-only export."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from dialogue import audition_backends as backends
from dialogue.minimax_tts import _atomic_json, _fingerprint
from emotion_arc.performance_plan import build_performance_plan, validate_plan


def read(folder):
    return json.loads((Path(folder) / 'session.json').read_text(encoding='utf-8'))


@contextlib.contextmanager
def edit(folder):
    """One writer across CLI processes and the local review server."""
    folder = Path(folder)
    with (folder / '.lock').open('a') as handle:
        from dialogue.file_lock import exclusive
        exclusive(handle, wait=True)
        data = read(folder)
        yield data
        data['revision'] += 1
        _atomic_json(folder / 'session.json', data)


def audio_path(folder, relative):
    root = Path(folder).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root / 'audio') or path.suffix != '.wav':
        raise ValueError('Invalid audio path')
    return path


def audio_check(folder, candidate):
    if candidate['status'] != 'complete':
        raise ValueError('候选音频尚未合成成功')
    path = audio_path(folder, candidate['audio'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != candidate['sha256']:
        raise ValueError('音频哈希不匹配，需要重新生成或恢复原文件')
    audio, rate = sf.read(path, dtype='float32')
    if rate != 32000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('音频采样无效')
    if np.max(np.abs(audio)) <= .00001:
        raise ValueError('音频为静音')
    return audio, rate


def candidate_rows(data, backend):
    voices = data['voices'].get(backend, {})
    for row in data['plan']:
        voice = voices.get(row['speaker'])
        if not voice:
            continue
        for mode in data['modes']:
            count = data['takes'] if mode == 'directed' and row['index'] in data['key_indices'] else 1
            for take in range(1, count + 1):
                request = backends.compile_request(row, backend, voice, mode)
                identity = {'schema': 1, 'index': row['index'], 'request': request, 'take': take,
                            'mode': mode, 'row': row}
                cid = _fingerprint(identity)
                yield {'id': cid, 'index': row['index'], 'backend': backend, 'mode': mode,
                       'take': take, 'request': request, 'status': 'pending',
                       'audio': 'audio/' + cid + '.wav'}


def prepare(source, folder, indices, *, takes=3, key_indices=None, plan_path=None,
            contextual=True, voices=None, modes=('neutral', 'directed', 'auto')):
    from .generator import _story_from_data
    folder, source = Path(folder).resolve(), Path(source).resolve()
    if folder.exists():
        raise ValueError('试听目录已存在；请续跑或使用新目录，避免覆盖已选音频')
    if not 1 <= takes <= 8 or not modes or any(m not in ('neutral','directed','auto') for m in modes):
        raise ValueError('Invalid takes or modes')
    raw = json.loads(source.read_text(encoding='utf-8'))
    story_data = raw.get('story', raw)
    story = _story_from_data(story_data, story_data.get('word_count', 0))
    indices = sorted(set(indices))
    if not indices or any(type(i) is not int or not 1 <= i <= len(story.segments) for i in indices):
        raise ValueError('Invalid segment indices')
    voice_map = raw.get('voice_map', raw.get('voice_bindings', {}))
    if voices and voices.get('minimax'):
        voice_map = voices['minimax']
    speakers = {s.speaker if s.type == 'dialogue' else 'narrator' for s in story.segments}
    if any(not voice_map.get(s) for s in speakers) or len({voice_map[s] for s in speakers}) != len(speakers):
        raise ValueError('原剧本需要完整且不同的 MiniMax 角色音色绑定')
    if plan_path:
        plan_data = json.loads(Path(plan_path).read_text(encoding='utf-8'))
        plan = plan_data if isinstance(plan_data, list) else plan_data['performance_plan']
        validate_plan(story, voice_map, plan)
        plan_origin = 'provided'
    else:
        plan = build_performance_plan(story, voice_map, contextual=contextual)
        plan_origin = 'contextual_llm' if contextual else 'neutral_offline'
    selected = [r for r in plan if r['index'] in indices]
    if key_indices is None:
        key_indices = [r['index'] for r in selected if r['type'] == 'dialogue']
    if any(i not in indices for i in key_indices):
        raise ValueError('关键句必须包含在试听片段中')
    data = {'schema': 1, 'revision': 0, 'title': story.title, 'source': str(source),
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'story': story.as_dict(), 'plan': selected, 'plan_origin': plan_origin,
            'indices': indices, 'key_indices': sorted(set(key_indices)), 'takes': takes, 'modes': list(modes),
            'voices': {'minimax': voice_map, 'doubao': (voices or {}).get('doubao', {})},
            'candidates': [], 'selections': {}, 'backend_status': {},
            'limitations': ['跨后端使用各自音色，不能把差异全部归因于情绪控制。',
                           '自动检查只覆盖音频完整性；音色身份与情绪贴合需要试听评分。']}
    for backend in data['voices']:
        data['candidates'].extend(candidate_rows(data, backend))
    folder.mkdir(parents=True)
    (folder / 'audio').mkdir()
    _atomic_json(folder / 'session.json', data)
    _atomic_json(folder / 'performance_plan.full.json', {'performance_plan': plan})
    return report(folder)


def configure(folder, backend, voices):
    if backend not in ('minimax', 'doubao') or not isinstance(voices, dict):
        raise ValueError('Invalid backend or voice map')
    with edit(folder) as data:
        if any(s['locked'] for key, s in data['selections'].items() if key.startswith(backend + ':')):
            raise ValueError('该后端已有锁定音频；更换音色请创建新试听项目')
        speakers = {r['speaker'] for r in data['plan']}
        if any(not isinstance(voices.get(s), str) or not voices[s].strip() for s in speakers):
            raise ValueError('请绑定试听中每一个角色的音色')
        if len({voices[s] for s in speakers}) != len(speakers):
            raise ValueError('不同角色必须使用不同音色')
        data['voices'][backend] = voices
        data['candidates'] = [c for c in data['candidates'] if c['backend'] != backend]
        data['candidates'].extend(candidate_rows(data, backend))
        data['selections'] = {k:v for k,v in data['selections'].items() if not k.startswith(backend+':')}
    return report(folder)


def write_audio(path, audio):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.wav', delete=False) as f:
        temporary = Path(f.name)
    try:
        sf.write(temporary, audio, 32000, subtype='FLOAT')
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, path)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def render(folder, *, backend=None, max_calls=100, retry_failed=False, synth=None):
    """Successful takes are immutable; each take has its own identity (no dedup).

    The file lock spans generation so another renderer cannot duplicate a paid call.
    A hard-killed 'generating' take is not silently charged again; --retry-failed
    explicitly permits recovery of such ambiguous outcomes.
    """
    if backend not in (None, 'minimax', 'doubao') or max_calls < 1:
        raise ValueError('Invalid render limits')
    synth = synth or backends.synthesize
    calls = 0
    # Work one take per transaction; review is available between network requests.
    for cid in [c['id'] for c in read(folder)['candidates']]:
        if calls >= max_calls:
            break
        with edit(folder) as data:
            c = next(c for c in data['candidates'] if c['id'] == cid)
            if backend and c['backend'] != backend:
                continue
            key = f"{c['backend']}:{c['index']}"
            if data['selections'].get(key, {}).get('locked'):
                continue
            if c['status'] == 'complete':
                try:
                    audio_check(folder, c)
                    continue
                except (ValueError, OSError, RuntimeError):
                    c.update(status='failed', error='缓存损坏；需明确重试')
            if c['status'] in ('failed', 'generating') and not retry_failed:
                continue
            speakers = {r['speaker'] for r in data['plan']}
            issues = backends.preflight(c['backend'], data['voices'][c['backend']], speakers)
            data['backend_status'][c['backend']] = issues
            if issues:
                continue
            # Detect stale/tampered request metadata before spending credentials.
            expected = next(x for x in candidate_rows(data,c['backend']) if x['index']==c['index'] and x['mode']==c['mode'] and x['take']==c['take'])
            if expected['id'] != cid or expected['request'] != c['request']:
                raise ValueError('候选请求与计划不匹配，请新建试听项目')
            c['status'] = 'generating'
            _atomic_json(Path(folder)/'session.json', data)
            calls += 1
            try:
                audio, rate = synth(c['request'])
                audio = np.asarray(audio, dtype=np.float32)
                if rate != 32000 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) <= .00001:
                    raise ValueError('后端返回的音频为空、静音或格式无效')
                digest = write_audio(audio_path(folder,c['audio']), audio)
                c.update(status='complete', sha256=digest, duration_s=round(len(audio)/rate, 3),
                         peak=float(np.max(np.abs(audio))), clipping_fraction=float(np.mean(np.abs(audio)>=1)))
                c.pop('error', None)
            except Exception as exc:
                # Avoid logging response bodies or credentials from arbitrary providers.
                c.update(status='failed', error=type(exc).__name__ + ': 合成失败；检查账户、网络及服务状态')
            print(f"{c['backend']} segment={c['index']} {c['mode']} take={c['take']} {c['status']}", flush=True)
    result = report(folder)
    result['calls_this_run'] = calls
    return result


def select(folder, cid, *, locked=False, ratings=None, expected_revision=None):
    if type(locked) is not bool:
        raise ValueError('locked must be boolean')
    ratings = ratings or {}
    if not isinstance(ratings, dict) or any(k not in ('identity','emotion','naturalness','continuity') or type(v) is not int or not 1 <= v <= 5 for k,v in ratings.items()):
        raise ValueError('评分必须是 1～5 的整数')
    with edit(folder) as data:
        if expected_revision is not None and data['revision'] != expected_revision:
            raise ValueError('试听项目已更新，请刷新后重试')
        c = next((c for c in data['candidates'] if c['id'] == cid), None)
        if c is None:
            raise ValueError('Unknown candidate')
        audio_check(folder,c)
        key = f"{c['backend']}:{c['index']}"
        old = data['selections'].get(key)
        if old and old['locked']:
            raise ValueError('该句已锁定，请先明确解锁')
        data['selections'][key] = {'candidate_id':cid,'locked':locked,'ratings':ratings}


def unlock(folder, backend, index):
    with edit(folder) as data:
        key = f'{backend}:{index}'
        if key not in data['selections']:
            raise ValueError('该句尚未选择候选')
        data['selections'][key]['locked'] = False


def export(folder, backend, *, preview=False):
    """Only locked, complete, hash-verified takes may be exported as selected.wav."""
    with edit(folder) as data:
        if backend not in data['voices']:
            raise ValueError('Unknown backend')
        chosen, rows = [], data['plan']
        for row in rows:
            candidates = [c for c in data['candidates'] if c['backend']==backend and c['index']==row['index']]
            selection = data['selections'].get(f"{backend}:{row['index']}", {})
            if preview:
                c = next((c for c in candidates if c['mode']=='directed' and c['status']=='complete'), None)
            else:
                c = next((c for c in candidates if c['id']==selection.get('candidate_id')),None)
                if not selection.get('locked'):
                    raise ValueError(f"第 {row['index']} 句尚未试听选择并锁定")
            if c is None:
                raise ValueError(f"第 {row['index']} 句缺少完整候选，禁止缺句导出")
            audio_check(folder,c)
            chosen.append(c)
        chunks = []
        for n, (row,c) in enumerate(zip(rows, chosen)):
            audio, rate = audio_check(folder,c)
            audio = audio.copy()
            fade = min(160,len(audio)//2)
            if fade:
                audio[:fade] *= np.linspace(0,1,fade)
                audio[-fade:] *= np.linspace(1,0,fade)
            chunks.append(audio)
            if n < len(rows)-1:
                pause = row['pause_after_s']
                if rows[n+1]['scene_id'] != row['scene_id'] or rows[n+1]['index'] != row['index']+1:
                    pause = max(pause,.9)
                following, _ = audio_check(folder,chosen[n+1])
                tail, head = np.flatnonzero(np.abs(audio)>.001), np.flatnonzero(np.abs(following)>.001)
                existing = ((len(audio)-1-tail[-1]) if tail.size else len(audio))/rate + (head[0] if head.size else len(following))/rate
                chunks.append(np.zeros(round(max(0,pause-existing)*rate),dtype=np.float32))
        name = backend + ('.preview-unreviewed.wav' if preview else '.selected.wav')
        path = Path(folder)/name
        digest = write_audio(path,np.concatenate(chunks))
        _atomic_json(Path(str(path)+'.manifest.json'), {
            'status':'unreviewed_preview' if preview else 'human_selected',
            'source_sha256':data['source_sha256'], 'indices':data['indices'],
            'scope':'full_story' if len(rows)==len(data['story']['segments']) else 'excerpt',
            'audio_sha256':digest, 'candidates':chosen, 'selections':data['selections'],
            'sample_rate':32000, 'session_revision':data['revision']})
        return str(path)


def report(folder):
    data = read(folder)
    speakers = {r['speaker'] for r in data['plan']}
    summary = {'title':data['title'], 'indices':data['indices'], 'backends':{}}
    for backend, voices in data['voices'].items():
        candidates = [c for c in data['candidates'] if c['backend']==backend]
        summary['backends'][backend] = {
            'blockers':backends.preflight(backend,voices,speakers),
            'total':len(candidates),
            **{s:sum(c['status']==s for c in candidates) for s in ('complete','pending','failed','generating')},
            'locked':sum(v['locked'] for k,v in data['selections'].items() if k.startswith(backend+':'))}
    _atomic_json(Path(folder)/'report.json',summary)
    return summary
