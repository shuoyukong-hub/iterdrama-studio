"""ATTS 消融实验 — 客观指标计算
Primary: 韵律（F0/能量/停顿/语速变化）
Aux: DNSMOS（SQUIM，区分度低仅作参考）
"""

import numpy as np
import soundfile as sf
import librosa

# ── 韵律指标（主）───────────────────────────────────────────

def compute_prosody(wav_path: str) -> dict:
    """扩展韵律指标：F0 / 能量 / 停顿 / 语速变化 / 动态范围。"""
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration_s = len(audio) / sr

    # F0 (pyin)
    f0, _, _ = librosa.pyin(audio, fmin=50, fmax=500, sr=sr)
    f0_valid = f0[~np.isnan(f0)]
    f0_mean = float(np.mean(f0_valid)) if len(f0_valid) > 10 else 0.0
    f0_std = float(np.std(f0_valid)) if len(f0_valid) > 10 else 0.0
    f0_range = float(np.max(f0_valid) - np.min(f0_valid)) if len(f0_valid) > 10 else 0.0

    # RMS energy
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    energy_mean = float(np.mean(rms_db))
    energy_std = float(np.std(rms_db))
    energy_range = float(np.max(rms_db) - np.min(rms_db))

    # Pause density (< −40 dB silence ratio)
    is_silence = rms_db < -40
    pause_ratio = float(np.mean(is_silence))

    # Pause count / average pause duration
    silence_runs = []
    in_silence = False
    run_start = 0
    for i, s in enumerate(is_silence):
        if s and not in_silence:
            run_start = i
            in_silence = True
        elif not s and in_silence:
            silence_runs.append(i - run_start)
            in_silence = False
    if in_silence:
        silence_runs.append(len(is_silence) - run_start)
    pause_count = len(silence_runs)
    avg_pause_frames = float(np.mean(silence_runs)) if silence_runs else 0.0
    avg_pause_s = avg_pause_frames * 512 / sr  # 512 hop length

    # Spectral centroid (brightness)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    centroid_std = float(np.std(centroid))

    # Zero-crossing rate (voicing)
    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=2048, hop_length=512)[0]
    zcr_std = float(np.std(zcr))

    return {
        "f0_mean_hz": round(f0_mean, 2),
        "f0_std_hz": round(f0_std, 2),
        "f0_range_hz": round(f0_range, 2),
        "energy_mean_db": round(energy_mean, 2),
        "energy_std_db": round(energy_std, 2),
        "energy_range_db": round(energy_range, 2),
        "pause_ratio": round(pause_ratio, 3),
        "pause_count": pause_count,
        "avg_pause_s": round(avg_pause_s, 3),
        "centroid_std": round(centroid_std, 2),
        "zcr_std": round(zcr_std, 4),
        "duration_s": round(duration_s, 2),
    }


# ── DNSMOS（辅，区分度低）──────────────────────────────────

_squim_model = None

def _get_squim():
    global _squim_model
    if _squim_model is None:
        import torchaudio
        bundle = torchaudio.pipelines.SQUIM_OBJECTIVE
        _squim_model = bundle.get_model()
    return _squim_model


def compute_dnsmos(wav_path: str, sr: int = 16000, chunk_s: float = 5.0) -> dict:
    """SQUIM 客观指标（分块均值）。区分度低，仅作参考。"""
    import torch
    audio, orig_sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)

    chunk_len = int(chunk_s * sr)
    n_chunks = max(1, len(audio) // chunk_len)
    mos_vals, stoi_vals, pesq_vals = [], [], []

    model = _get_squim()
    with torch.no_grad():
        for i in range(n_chunks):
            start = i * chunk_len
            chunk = audio[start:start + chunk_len]
            audio_t = torch.from_numpy(chunk).float().unsqueeze(0)
            m, s, p = model(audio_t)
            mos_vals.append(float(m.mean()))
            stoi_vals.append(float(s.mean()))
            pesq_vals.append(float(p.mean()))

    return {
        "mos": round(sum(mos_vals) / len(mos_vals), 3),
        "stoi": round(sum(stoi_vals) / len(stoi_vals), 3),
        "pesq": round(sum(pesq_vals) / len(pesq_vals), 3),
        "n_chunks": n_chunks,
    }


# ── 综合入口 ──────────────────────────────────────────────

def compute_all_metrics(wav_path: str) -> dict:
    result = {}
    try:
        result["prosody"] = compute_prosody(wav_path)
    except Exception as e:
        result["prosody"] = {"error": str(e)[:100]}
    try:
        result["dnsmos"] = compute_dnsmos(wav_path)
    except Exception as e:
        result["dnsmos"] = {"error": str(e)[:100]}
    return result


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else "inbox/5char_audio/demo_5char.wav"
    r = compute_all_metrics(path)
    print(json.dumps(r, ensure_ascii=False, indent=2))
