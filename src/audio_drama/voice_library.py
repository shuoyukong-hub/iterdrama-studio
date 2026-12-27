"""Offline voice catalogue: preserve metadata provenance; never invent acoustic labels.

This catalogue does not create provider voices, upload recordings or choose voices
for production. Audition approval and account availability remain explicit.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = 'voice_library_v1'
DOUBAO_SOURCE = 'https://docs.volcengine.com/docs/doubao-voice/list-speakers-large-model-sound-list-new-interface?lang=zh'


def declared_gender(description, tags=''):
    values = set()
    for text in (description, tags):
        if re.search(r'女性|女声|(?:^|[。；，, ])女(?:[，, ]|$)|\bfemale\b', text):
            values.add('female')
        if re.search(r'男性|男声|(?:^|[。；，, ])男(?:[，, ]|$)|\bmale\b', text):
            values.add('male')
    return next(iter(values)) if len(values) == 1 else 'unknown'


def declared_age(description):
    # Return source wording; do not turn a perceived age or broad range into exact age.
    match = re.search(r'\d{1,2}\s*[-至]\s*\d{1,2}(?:\s*岁)?|\d{1,2}岁|青年至中年|中年|老年|青年|年轻|幼女|少年|young_adult|middle_aged|elderly|adult|teen|child', description)
    return match.group() if match else 'unknown'


def entry(identity, name, provider, kind, gender, age, description, source):
    return {
        'id': identity, 'name': name, 'provider': provider, 'kind': kind,
        'voice_id': None, 'resource_id': None,
        'profile': {'gender': gender, 'age_label': age, 'description': description,
                    'languages': [], 'tags': [], 'role_suitability': [],
                    'acoustic': {'pitch': None, 'texture': [], 'accent': None, 'habitual_speed': None}},
        'samples': [], 'capabilities': {'emotions': [], 'context_texts': 'unknown'},
        'provenance': {'source': source, 'label_basis': 'source_declared',
                       'listening_verified': False},
        'review': {'status': 'pending', 'reviewer': None, 'notes': ''},
        'availability': {'status': 'unverified', 'account_verified': False},
    }


def validate_catalog(catalog):
    if not isinstance(catalog, dict) or catalog.get('schema_version') != SCHEMA or not isinstance(catalog.get('voices'), list):
        raise ValueError('Invalid voice catalogue')
    ids = set()
    for row in catalog['voices']:
        if not isinstance(row.get('id'), str) or not row['id'] or row['id'] in ids:
            raise ValueError('Voice ids must be nonempty and unique')
        ids.add(row['id'])
        for key in ('profile', 'provenance', 'review', 'availability', 'capabilities'):
            if not isinstance(row.get(key), dict):
                raise ValueError('Missing voice field: ' + key)
        if row['review'].get('status') not in {'pending', 'approved', 'rejected'}:
            raise ValueError('Invalid review status')
        if row['profile'].get('gender') not in {'male', 'female', 'neutral', 'unknown'}:
            raise ValueError('Invalid gender label')
        if row['provider'] == 'doubao' and (not row.get('voice_id') or not row.get('resource_id')):
            raise ValueError('Doubao entries require voice_id and resource_id')
        if not isinstance(row.get('samples'), list):
            raise ValueError('Missing sample list')
    return catalog


def catalog(rows):
    return validate_catalog({'schema_version': SCHEMA, 'voices': rows})


def build_local_catalog(root):
    """Recover only unambiguous in-project samples; archive all original declarations."""
    root = Path(root).resolve()
    source = root / 'configs/speaker_registry.json'
    legacy = json.loads(source.read_text(encoding='utf-8'))['speaker_registry']
    rows, audit = [], []
    for key, info in legacy.items():
        stored = info.get('ref_audio', '')
        original = Path(stored) if Path(stored).is_absolute() else root / stored
        # Only relocate a basename that also matches the registry id. No fuzzy audio substitution.
        basename = stored.replace('\\', '/').rsplit('/', 1)[-1]
        recovered = root / 'configs/voice_refs' / basename
        audio = original if stored and original.is_file() else None
        if audio is None and Path(basename).stem == key and recovered.is_file():
            audio = recovered
        description, tags = info.get('desc', ''), info.get('style_hint', '')
        g1, g2 = declared_gender(description), declared_gender('', tags)
        conflict = g1 != 'unknown' and g2 != 'unknown' and g1 != g2
        record = {'legacy_id': key, 'stored_path': stored, 'original_path_exists': original.is_file(),
                  'resolved_path': audio.relative_to(root).as_posix() if audio and audio.is_relative_to(root) else str(audio) if audio else None,
                  'description': description, 'style_hint': tags, 'gender_label_conflict': conflict,
                  'status': 'recovered_pending_review' if audio else 'missing_audio'}
        audit.append(record)
        if audio is None:
            continue
        import soundfile as sf
        try:
            meta = sf.info(str(audio))
        except (RuntimeError, OSError):
            record['status'] = 'unreadable_audio'
            continue
        row = entry('local:' + key, key, 'local', 'reference_audio',
                    declared_gender(description, tags), declared_age(description), description,
                    'configs/speaker_registry.json#' + key)
        row['profile']['languages'] = [info['language']] if info.get('language') else []
        row['profile']['tags'] = [t.strip() for t in tags.split(',') if t.strip()]
        row['provenance'].update(label_basis='legacy_unverified', original=info)
        row['availability']['status'] = 'local_file_present'
        row['review']['notes'] = '原描述未听审；不得把剧情情绪当成固定音色。'
        row['samples'] = [{'path': record['resolved_path'], 'transcript': info.get('transcript', ''),
                          'transcript_verified': False, 'duration_s': round(meta.duration, 3),
                          'sample_rate': meta.samplerate, 'channels': meta.channels,
                          'sha256': hashlib.sha256(audio.read_bytes()).hexdigest()}]
        rows.append(row)
    return catalog(rows), {'registry_entries': len(legacy), 'recovered_samples': len(rows),
                          'gender_label_conflicts': sum(r['gender_label_conflict'] for r in audit),
                          'entries': audit}


def import_doubao(pages, source=DOUBAO_SOURCE):
    """Accept one or more genuine ListSpeakers response objects; reject API errors.

    Imported entries remain unverified. Sample URLs are recorded, never fetched.
    Missing metadata remains unknown rather than being inferred from voice IDs.
    """
    if isinstance(pages, dict):
        pages = [pages]
    if not isinstance(pages, list) or not pages:
        raise ValueError('Expected ListSpeakers response(s)')
    rows = {}
    for page in pages:
        if not isinstance(page, dict) or page.get('ResponseMetadata', {}).get('Error'):
            raise ValueError('Provider returned an error')
        result = page.get('Result', page)
        if not isinstance(result, dict) or not isinstance(result.get('Speakers'), list):
            raise ValueError('Missing Speakers list')
        for raw in result['Speakers']:
            voice, resource = raw.get('VoiceType'), raw.get('ResourceID')
            if not isinstance(voice, str) or not voice or not isinstance(resource, str) or not resource:
                raise ValueError('Missing VoiceType/ResourceID')
            identity = 'doubao:' + resource + ':' + voice
            gender = {'女': 'female', '男': 'male', 'female': 'female', 'male': 'male',
                      '中性': 'neutral'}.get(raw.get('Gender'), 'unknown')
            row = entry(identity, raw.get('Name') or voice, 'doubao', 'provider_voice',
                        gender, raw.get('Age') or 'unknown', raw.get('Description') or '', source)
            row.update(voice_id=voice, resource_id=resource)
            row['profile']['languages'] = [x['Language'] for x in raw.get('Languages', []) if x.get('Language')]
            row['profile']['tags'] = list(raw.get('NormalLabels') or []) + list(raw.get('SpecialLabels') or [])
            row['capabilities']['emotions'] = [x['Value'] for x in raw.get('Emotions', []) if x.get('Value')]
            # Capability of the currently integrated HTTP 2.0 endpoint; do not
            # assume clone/design or 3.0 voices support the same request contract.
            row['capabilities']['context_texts'] = True if resource == 'seed-tts-2.0' else 'unknown'
            row['provenance']['original'] = raw
            row['samples'] = [{'url': raw.get('TrialURL'), 'language': x.get('Language'),
                               'transcript': x.get('Text', ''), 'transcript_verified': False}
                              for x in (raw.get('Languages') or [{}])]
            if identity in rows and rows[identity] != row:
                raise ValueError('Conflicting duplicate provider voice: ' + identity)
            rows[identity] = row
    return catalog(list(rows.values()))


def filter_voices(data, *, gender=None, age=None, query='', include_pending=False):
    validate_catalog(data)
    result = []
    for row in data['voices']:
        if not include_pending and row['review']['status'] != 'approved':
            continue
        p = row['profile']
        if gender and p['gender'] != gender:
            continue
        if age and age not in p['age_label']:
            continue
        if query and query.casefold() not in json.dumps(p, ensure_ascii=False).casefold():
            continue
        result.append(row)
    return result
