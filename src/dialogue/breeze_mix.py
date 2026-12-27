"""Mix speech in 24 kHz. Preserve breaths and the dynamics of each role."""
from __future__ import annotations

import math
import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .breeze import RATE, check

METER = pyln.Meter(RATE)


def integrated(x):
    # Padding for very short acknowledgements on the 400 ms loudness meter.
    y = np.pad(x, (0, max(0, RATE//2 - len(x))))
    value = METER.integrated_loudness(y)
    if not math.isfinite(value):
        raise ValueError("音量过小，无法可靠拼接")
    return float(value)


def edges(x):
    """Trim only the outer silence. Keep guard samples beyond detected speech."""
    n = RATE // 100
    frames = np.pad(x, (0, (-len(x)) % n)).reshape(-1, n)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    loud = np.percentile(rms, 95)
    active = np.flatnonzero(rms > max(.00055, loud * .013))
    if len(active) == 0:
        raise ValueError("片段没有有效发声")
    a = max(0, (active[0]-7)*n)
    b = min(len(x), (active[-1]+1+10)*n)
    y = x[a:b].copy()
    fade = min(len(y)//4, round(RATE*.004))
    w = np.linspace(0, 1, fade, dtype=np.float32)
    y[:fade] *= w
    y[-fade:] *= w[::-1]
    return y, int(active[0]*n - a), int(b-(active[-1]+1)*n if (active[-1]+1)*n < b else 0)


def shorten_silence(x, cap=.78):
    """Remove only the middle of long, almost silent gaps within a single take."""
    n = RATE // 100
    frames = np.pad(x, (0, (-len(x)) % n)).reshape(-1, n)
    quiet = np.max(np.abs(frames), axis=1) < .00075
    bounds = np.flatnonzero(np.diff(np.pad(quiet.astype(int), 1))).reshape(-1, 2)
    kept, pos, total = [], 0, 0
    for a, b in bounds:
        if a == 0 or b == len(quiet) or (b-a) <= 100 * cap + 5:
            continue
        cut = int(a*n + round(cap*RATE/2))
        length = int((b-a)*n - round(cap*RATE))
        kept.append(x[pos:cut])
        pos = cut + length
        total += length
    return np.concatenate([*kept, x[pos:]]) if total else x, total


def limit_transients(x):
    """Smooth local gain around isolated plosives; keep quiet phrases audible."""
    hop = RATE // 1000
    blocks = np.pad(x, (0, (-len(x)) % hop)).reshape(-1, hop)
    peak = np.max(np.abs(blocks),axis=1)
    envelope = maximum_filter1d(peak, size=49, mode="nearest")
    gains = np.minimum(1., 10**(-1.9/20) / np.maximum(envelope, .00001))
    gains = uniform_filter1d(gains, size=39, mode="nearest")
    curve = np.interp(np.arange(len(x)), np.arange(len(gains))*hop, gains)
    return x * curve.astype(np.float32), float(-20*np.log10(np.min(gains)))


def render_mix(takes, *, target=-19.0):
    """takes: ordered (samples, role, desired silence *after*, level trim in dB)."""
    if not takes:
        raise ValueError("不能合成空剧本")
    blocks, removed = [], []
    norms = {}
    for x, speaker, pause, trim in takes:
        check(x)
        if not 0 <= pause <= 2 or not -9 <= trim <= 6:
            raise ValueError("片段停顿或音量超出范围")
        y, head, tail = edges(x)
        y, savings = shorten_silence(y, .63 if speaker=="narrator" else .84)
        removed.append(savings)
        level = integrated(y)
        norms.setdefault(speaker, []).append(level)
        blocks.append((y, speaker, pause, trim, head, tail, level))
    role_levels = {role: float(np.median(levels)) for role, levels in norms.items()}
    pad = int(.12 * RATE)
    parts = [np.zeros(pad, dtype=np.float32)]
    timeline = []
    at = pad
    for i, (y, speaker, pause, trim, head, tail, level) in enumerate(blocks):
        anchor = role_levels[speaker]
        gain = target - anchor + .66 * (anchor - level) + trim
        gain = float(np.clip(gain, -14, 12))
        parts.append(y * (10**(gain/20)))
        last = i + 1 == len(blocks)
        gap = round(.38 * RATE) if last else max(0, round(pause*RATE) - tail - blocks[i+1][4])
        parts.append(np.zeros(gap, dtype=np.float32))
        timeline.append(dict(start=at, end=at+len(y), active_start=at+head, removed_silence=removed[i],
                             active_end=at+len(y)-tail, added_pause=gap, gain_db=round(gain, 3)))
        at += len(y) + gap
    full = np.concatenate(parts)
    full, reduction = limit_transients(full)
    initial = integrated(full)
    # Oversample to check for intersample peaks after local gain control.
    peak = max(float(np.max(np.abs(resample_poly(x, 4, 1))))
               for x in np.array_split(full, max(1, math.ceil(len(full)/(RATE*12)))))
    correction = min(target - initial, -1.5 - 20 * math.log10(peak))
    full *= 10**(correction / 20)
    check(full)
    return full, timeline, {
        "duration_s": len(full)/RATE, "integrated_lufs": round(integrated(full), 2),
        "peak_dbfs": round(20 * math.log10(float(np.max(np.abs(full)))), 3),
        "estimated_true_peak_dbtp": round(20 * math.log10(peak) + correction, 3),
        "gain_db": round(correction, 3), "rate": RATE,
        "max_reduction_db": round(reduction, 3), "removed_silence_s": sum(removed)/RATE,
    }

