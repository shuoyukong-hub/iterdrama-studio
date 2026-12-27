"""Validated acting annotations, independent of any speech provider.

Offsets refer to Unicode characters in the unmodified spoken text, not bytes.
Unsupported controls must be reported by adapters rather than silently simulated.
"""
from __future__ import annotations

from .performance_plan import ACTIONS, number


def annotations(row):
    text = row['text']
    out = {}
    for key in ('intention', 'delivery'):
        value = row.get(key, '')
        if not isinstance(value, str) or len(value) > 600:
            raise ValueError(f'{key} must be a string of at most 600 characters')
        out[key] = value.strip()
    emphasis = row.get('emphasis', [])
    if not isinstance(emphasis, list) or len(emphasis) > 5:
        raise ValueError('emphasis must contain at most five text excerpts')
    if any(not isinstance(x, str) or not x or x not in text for x in emphasis):
        raise ValueError('emphasis must quote the original spoken text')
    out['emphasis'] = emphasis
    pauses = row.get('pauses', [])
    if not isinstance(pauses, list) or len(pauses) > 8:
        raise ValueError('pauses must be a list of at most eight internal pauses')
    seen = set()
    out['pauses'] = []
    for pause in pauses:
        offset = pause['offset']
        if type(offset) is not int or not 0 < offset < len(text) or offset in seen:
            raise ValueError('pause offsets must be distinct internal character boundaries')
        seen.add(offset)
        out['pauses'].append({'offset': offset, 'seconds': round(number(pause['seconds'], .01, 1.2, 'pause'), 2)})
    out['pauses'].sort(key=lambda p: p['offset'])
    offset = row.get('action_offset', len(text))
    if type(offset) is not int or not 0 <= offset <= len(text):
        raise ValueError('action_offset is outside the spoken text')
    out['action_offset'] = offset
    if row.get('action', '') not in ACTIONS:
        raise ValueError('Invalid action')
    return out


def minimax_text(row):
    ann = annotations(row)
    inserts = {}
    for p in ann['pauses']:
        inserts[p['offset']] = f"<#{p['seconds']:.2f}#>"
    if row.get('action'):
        offset = ann['action_offset']
        inserts[offset] = inserts.get(offset, '') + f"({row['action']})"
    return ''.join(inserts.get(i, '') + c for i, c in enumerate(row['text'])) + inserts.get(len(row['text']), '')


def director_instruction(row):
    """Instructions are sent separately, never prepended to speakable text."""
    ann = annotations(row)
    if row['speaker'] == 'narrator':
        return '使用稳定、自然的中性旁白，不模仿角色，不喊叫，不添加笑声或叹气。'
    parts = [f"情绪：{row['emotion']}。保持该角色的音色身份，准确朗读原文，不添加台词。"]
    if ann['intention']:
        parts.append('说话目的：' + ann['intention'])
    if ann['delivery']:
        parts.append('表演方式：' + ann['delivery'])
    if ann['emphasis']:
        parts.append('重音落在：' + '、'.join(ann['emphasis']))
    for p in ann['pauses']:
        parts.append(f"在「{row['text'][:p['offset']]}」之后停顿约 {p['seconds']} 秒。")
    if row.get('action'):
        where = '开头' if ann['action_offset'] == 0 else f"第 {ann['action_offset']} 个字之后"
        parts.append(f"在{where}加入 {row['action']}，不要读出动作名称。")
    return '\n'.join(parts)
