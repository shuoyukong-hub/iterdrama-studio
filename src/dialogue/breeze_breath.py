
"""Reduce isolated, non-tonal inhalations without cutting samples or consonants."""
from __future__ import annotations

import re
import numpy as np


def protected(row):
    state = row.get("voice_scene", {}).get("state", "plain")
    if row.get("speaker") == "narrator" or row.get("manual_acting") or row.get("action"):
        return True
    if state in {"breathless","holding_tears","hushed"}:
        return True
    cue = row.get("delivery","")
    return bool(re.search(r"耳语|低语|悄声|轻喘|喘息|喘气|气声|叹气|抽泣|抽噎|哽咽|吸一口气|长吸", cue))


def smooth_breaths(audio, row, rate=24000):
    """Lower only detached probable breaths. Boundaries and timing stay intact.

    Relative level, voicing, spectrum and isolation are all required. Never
    gate a continuous noise floor, a touching consonant or a voiced syllable.
    """
    if protected(row) or len(audio) < rate*.6:
        return audio, []
    h = rate // 100
    samples = np.asarray(audio)
    frames = samples[:len(samples)//h*h].reshape(-1,h)
    rms = np.sqrt(np.mean(frames.astype(float)**2,axis=1))
    scale = np.percentile(rms,95)
    if not np.isfinite(scale) or scale < .001:
        return audio, []
    db = 20*np.log10(rms / scale + 1e-9)
    out, log = audio, []
    # Very short terminal codec bursts occasionally follow an otherwise
    # complete decay. Do not fade the last syllable or shorten the clip.
    active = np.flatnonzero(db > -36)
    if active.size:
        end = int(active[-1])+1
        start = end-1
        while start and db[start-1] > -38:
            start -= 1
        if (len(db)-end <= 8 and end-start <= 4 and start >= 10
                and db[start-8:start].max() < -40 and db[start:end].max() < -9
                and db[:start-8].max() > -6):
            out = samples.copy()
            a, b = (start-2)*h, start*h
            out[a:b] *= np.linspace(1.,.10,b-a)
            out[b:] *= .10
            log.append(dict(kind="end_burst", start_s=start/100, end_s=end/100,
                            peak_relative_db=round(float(db[start:end].max()),2), rms_change_db=-20.))
    spans = []
    for start, end in np.flatnonzero(np.diff(np.pad((db > -42).astype(int), 1))).reshape(-1,2):
        if spans and start - spans[-1][1] < 4:
            spans[-1][1] = int(end)
        else:
            spans.append([int(start),int(end)])
    for i, (start,end) in enumerate(spans):
        if not 12 <= end-start <= 55 or start < 4 or end > len(db)-4:
            continue
        if i == 0 or i == len(spans)-1:
            continue
        # Require louder material to either side and guard isolated /s/ and /sh/.
        maximum = float(db[start:end].max())
        if not -39 <= maximum <= -10:
            continue
        if min(db[max(0,start-140):start].max(),db[end:end+140].max()) < -14:
            continue
        chunk = samples[start*h:end*h]
        blocks = np.lib.stride_tricks.sliding_window_view(chunk,3*h)[::h].astype(float)
        corr = np.fft.irfft(abs(np.fft.rfft(blocks,n=6*h))**2)
        periodic = np.max(corr[:,rate//450:rate//75],axis=1)/np.maximum(corr[:,0],1e-10)
        if np.percentile(periodic,90) > .39 or np.median(periodic) > .29:
            continue
        spec = (abs(np.fft.rfft(blocks*np.hanning(3*h)))**2).sum(axis=0)
        freq = np.fft.rfftfreq(3*h,1/rate)
        if spec[freq<400].sum() > .12*spec.sum() or spec[freq>4700].sum() > .30*spec.sum():
            continue
        if out is audio:
            out = samples.copy()
        reduction = 11. if maximum > -27 else 9.
        ramp = min(3*h,len(chunk)//4)
        env = np.ones(len(chunk))
        env[:ramp] = .5 - .5*np.cos(np.linspace(0,np.pi,ramp))
        env[-ramp:] = env[:ramp][::-1]
        out[start*h:end*h] *= 1-(1-10**(-reduction/20))*env
        y = out[start*h:end*h]
        change = 10*np.log10(np.sum(y.astype(float)**2)/np.sum(chunk.astype(float)**2))
        log.append(dict(kind="breath", start_s=start/100, end_s=end/100, peak_relative_db=round(maximum,2),
                        rms_change_db=round(float(change),2)))
    return out, log
