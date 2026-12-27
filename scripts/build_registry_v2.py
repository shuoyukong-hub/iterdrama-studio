#!/usr/bin/env python3
"""生成 speaker_registry_v2.json — 从 AISHELL-3 spk-info.txt + WAV 目录"""
import json, os, sys, re

ATTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPK_INFO = os.path.join(ATTS, 'data/tts/aishell3_data/spk-info.txt')
WAV_DIR = os.path.join(ATTS, 'data/tts/aishell3_data/train/wav')

AGE_MAP = {'A': 1, 'B': 3, 'C': 4, 'D': 5}
# AISHELL-3 年龄组: A<14, B=14-25, C=26-40, D>41
# 映射到 1-5: 1=child, 3=young_adult, 4=adult, 5=elderly
# B 组(14-25)映射为 young_adult=3

registry = {}

# ── 解析 spk-info.txt ──
with open(SPK_INFO) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 3:
            continue
        spk_id, age_group, gender = parts[0], parts[1], parts[2]
        
        wav_subdir = os.path.join(WAV_DIR, spk_id)
        if not os.path.isdir(wav_subdir):
            continue

        # 找第一个 WAV 作为 ref
        wavs = sorted([f for f in os.listdir(wav_subdir) if f.endswith('.wav')])
        if not wavs:
            continue
        ref_audio = os.path.join(wav_subdir, wavs[0])

        age_val = AGE_MAP.get(age_group, 3)
        
        # 默认 style 值（基于年龄+性别）
        if age_group == 'A':
            style = {'age_group': 1, 'warmth': 5, 'confidence': 3, 'seriousness': 2, 'emotion_range': 3}
            acoustic = {'energy': 4, 'pitch': 5, 'speech_rate': 4}
        elif age_group == 'D':
            style = {'age_group': 5, 'warmth': 4, 'confidence': 4, 'seriousness': 4, 'emotion_range': 3}
            acoustic = {'energy': 2, 'pitch': 2, 'speech_rate': 2}
        elif age_group == 'C':
            style = {'age_group': 4, 'warmth': 3, 'confidence': 4, 'seriousness': 4, 'emotion_range': 3}
            acoustic = {'energy': 3, 'pitch': 3, 'speech_rate': 3}
        else:  # B (14-25)
            style = {'age_group': 3, 'warmth': 3, 'confidence': 3, 'seriousness': 3, 'emotion_range': 4}
            acoustic = {'energy': 4, 'pitch': 4, 'speech_rate': 4}
        
        registry[spk_id] = {
            'ref_audio': ref_audio,
            'gender': gender,
            'age_group_orig': age_group,
            'style': style,
            'acoustic': acoustic,
            'accent': parts[3] if len(parts) > 3 else 'unknown',
        }

# ── 补充 narrator 默认音色 ──
registry['aishell3_ssb0261'] = registry.get('SSB0261', {
    'ref_audio': os.path.join(WAV_DIR, 'SSB0261', 'SSB02610175.wav'),
    'gender': 'male',
    'style': {'age_group': 3, 'warmth': 3, 'confidence': 4, 'seriousness': 3, 'emotion_range': 3},
    'acoustic': {'energy': 2, 'pitch': 3, 'speech_rate': 3},
})

output = {
    'speaker_registry': registry,
    '_meta': {'source': 'AISHELL-3', 'total': len(registry), 'has_vectors': True}
}

out_path = os.path.join(ATTS, 'LLM', 'speaker_registry_v2.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f'✅ speaker_registry_v2.json 已生成')
print(f'   路径: {out_path}')
print(f'   共 {len(registry)} 个 speaker')

# 统计年龄组
from collections import Counter
age_dist = Counter()
gender_dist = Counter()
for v in registry.values():
    age_dist[v.get('age_group_orig', '?')] += 1
    gender_dist[v.get('gender', '?')] += 1
print(f'   年龄分布: {dict(sorted(age_dist.items()))}')
print(f'   性别分布: {dict(gender_dist.items())}')
