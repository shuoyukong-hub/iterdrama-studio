"""Small, auditable adapters for controlled listening experiments."""
from __future__ import annotations

import base64
import codecs
import json
import os
import uuid
from pathlib import Path

import numpy as np

from emotion_arc.acting import annotations, director_instruction
from .minimax_tts import API_BASE, build_minimax_request, synthesize_minimax_request

DOUBAO_URL = 'https://openspeech.bytedance.com/api/v3/tts/unidirectional'
ROOT = Path(__file__).resolve().parents[2]


def setting(name):
    if os.getenv(name, '').strip():
        return os.environ[name].strip()
    for env in (ROOT.parent / '.env', ROOT / '.env'):
        if env.exists():
            for line in env.read_text(encoding='utf-8').splitlines():
                key, sep, value = line.partition('=')
                if sep and key.strip() == name and value.strip():
                    return value.strip().strip('\"\'')
    return ''


def preflight(backend, voices, speakers):
    if backend not in ('minimax', 'doubao'):
        return ['未知后端']
    issues = []
    if not setting('MINIMAX_API_KEY' if backend == 'minimax' else 'DOUBAO_API_KEY'):
        issues.append('缺少 ' + ('MINIMAX_API_KEY' if backend == 'minimax' else 'DOUBAO_API_KEY'))
    missing = sorted(s for s in speakers if not isinstance(voices.get(s), str) or not voices[s].strip())
    if missing:
        issues.append('缺少角色音色：' + '、'.join(missing))
    bound = [voices[s] for s in speakers if s not in missing]
    if len(set(bound)) != len(bound):
        issues.append('不同角色不得共用音色')
    return issues


def compile_request(row, backend, voice, mode='directed'):
    if mode not in ('neutral', 'directed', 'auto'):
        raise ValueError('Unknown rendition mode')
    annotations(row)
    controlled = dict(row)
    if mode == 'neutral':
        controlled.update(emotion='neutral', intensity=.3, speed=1., action='',
                          pauses=[], emphasis=[], intention='', delivery='平静自然地朗读。')
    if backend == 'minimax':
        payload = build_minimax_request(controlled['text'], voice,
            emotion=controlled['emotion'], speed=controlled['speed'], action=controlled.get('action', ''),
            pauses=controlled.get('pauses'), action_offset=controlled.get('action_offset'), auto_emotion=mode == 'auto')
        return {'backend': backend, 'endpoint': API_BASE, 'payload': payload,
                'unsupported_controls': [k for k in ('intention', 'delivery', 'emphasis') if controlled.get(k)],
                'control_notes': ['intensity 不作为独立情绪强度发送；音色由 voice_id 固定。']}
    if backend == 'doubao':
        # Instructions are intentionally separate from the spoken script.
        additions = {'context_texts': [director_instruction(controlled)]} if mode != 'auto' else {}
        return {'backend': backend, 'endpoint': DOUBAO_URL, 'resource_id': 'seed-tts-2.0',
                'payload': {'req_params': {'text': row['text'], 'speaker': voice,
                    'audio_params': {'format': 'pcm', 'sample_rate': 32000,
                        'speech_rate': round((controlled['speed']-1)*100), 'loudness_rate': 0},
                    'additions': json.dumps(additions, ensure_ascii=False)}},
                'unsupported_controls': ['intensity'],
                'control_notes': ['重音、动作和句内停顿以自然语言指令表达，非精确时序保证。',
                                  '不同供应商的音色不相同；跨后端比较是整个配音方案比较。']}
    raise ValueError('Unknown backend')


def json_events(chunks):
    """Accept chunk-split UTF-8 and concatenated/line-delimited JSON objects."""
    decoder = codecs.getincrementaldecoder('utf-8')()
    parser, buffer = json.JSONDecoder(), ''
    for chunk in chunks:
        buffer += decoder.decode(chunk)
        if len(buffer) > 16_000_000:
            raise ValueError('Speech response event is too large')
        while buffer.strip():
            buffer = buffer.lstrip()
            try:
                obj, end = parser.raw_decode(buffer)
            except json.JSONDecodeError:
                break
            yield obj
            buffer = buffer[end:]
    buffer += decoder.decode(b'', final=True)
    if buffer.strip():
        raise ValueError('Truncated or malformed speech response')


def decode_doubao(events):
    chunks, complete, total = [], False, 0
    for event in events:
        if not isinstance(event, dict) or event.get('code') not in (0, 20000000):
            # Do not write provider messages to logs; some services echo request details.
            raise RuntimeError(f"Doubao synthesis failed, code={event.get('code') if isinstance(event,dict) else 'invalid'}")
        if complete:
            raise ValueError('Unexpected data after speech completion')
        if event.get('data'):
            data = base64.b64decode(event['data'], validate=True)
            total += len(data)
            if total > 32_000_000:
                raise ValueError('Speech response exceeds per-line size limit')
            chunks.append(data)
        complete = event['code'] == 20000000
    # Current API documents code=0 data events followed by HTTP EOF; old endpoint
    # deployments additionally send 20000000. Transport truncation still raises.
    raw = b''.join(chunks)
    if not raw or len(raw) % 2:
        raise ValueError('Empty or invalid PCM response')
    return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768, 32000


def synthesize(request):
    if request['backend'] == 'minimax':
        return synthesize_minimax_request(request['payload'])
    if request['backend'] != 'doubao':
        raise ValueError('Unknown backend')
    key = setting('DOUBAO_API_KEY')
    if not key:
        raise RuntimeError('缺少 DOUBAO_API_KEY')
    import requests
    # No transparent retries: a timeout may already have consumed paid generation.
    with requests.post(DOUBAO_URL, json=request['payload'], headers={
        'X-Api-Key': key, 'X-Api-Resource-Id': 'seed-tts-2.0',
        'X-Api-Request-Id': str(uuid.uuid4()), 'Content-Type': 'application/json',
    }, timeout=(10, 60), stream=True) as response:
        if response.status_code != 200:
            raise RuntimeError(f'Doubao HTTP {response.status_code}')
        return decode_doubao(json_events(response.iter_content(chunk_size=8192)))
