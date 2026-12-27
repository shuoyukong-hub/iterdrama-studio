"""Conservative, local feedback for Mandarin speech. No source-text edits.

Transcriptions are evidence, not labels. Scores compare readings of the same
utterance. A pronunciation prompt is never counted as a verified sound.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from statistics import median

import numpy as np
from pypinyin import Style, lazy_pinyin, pinyin

VERSION = "voice-review-1.2.1"
SEED_SCHEME = "voice-review-1"
RATE = 32000
HAN = re.compile(r"[\u3400-\u9fff]+")
ROMAN = re.compile(r"(?<![A-Za-z0-9])[a-z]{2,16}(?![A-Za-z0-9])")
NUMBERS = frozenset("零〇一二两三四五六七八九十百千万亿0123456789")
PROTECTED = NUMBERS | frozenset("不没未无莫勿别禁仅才先后")
# Only disambiguate phrases whose meaning is fixed. Keep the source for
# subtitles. The rightmost Han string is an ASR comparison anchor only.
PHRASES = {
    "长出一口气": ("chang2出一口气", "常出一口气"),
    "长叹一声": ("chang2叹一声", "常叹一声"),
    "系鞋带": ("ji4鞋带", "记鞋带"),
    "系好安全带": ("ji4好安全带", "记好安全带"),
    "系紧安全带": ("ji4紧安全带", "记紧安全带"),
}


def plain(text):
    s = unicodedata.normalize("NFKC", text).lower()
    return "".join(q for q in s if q.isalnum())


@lru_cache(maxsize=1800)
def sounds(text, tone=False):
    # Use word context and compare ordinary homophones by syllable.
    s = plain(text)
    z = lazy_pinyin(
        s,
        style=Style.TONE3 if tone else Style.NORMAL,
        errors=lambda x: list(x),
        neutral_tone_with_five=True,
    )
    if len(z) != len(s):
        z = [lazy_pinyin(c, style=Style.TONE3 if tone else Style.NORMAL)[0] for c in s]
    return tuple(z)


@lru_cache(maxsize=1536)
def possible(char):
    if not HAN.fullmatch(char):
        return {char}
    return set(pinyin(char, style=Style.NORMAL, heteronym=True)[0])


def parse_readings(text):
    """Explicit per-work glossary. Never silently insert words or change numbers."""
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("发音表需要 4096 字以内的纯文本")
    manual = {}
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        src, sep, dst = (q.strip() for q in line.partition("="))
        ok = sep and len(src) <= 24 and len(dst) <= 16 and HAN.fullmatch(dst)
        if ok and HAN.fullmatch(src):
            ok = len(src) == len(dst) and all(
                a == b
                or (
                    a not in PROTECTED
                    and b not in PROTECTED
                    and bool(possible(a) & possible(b))
                )
                for a, b in zip(src, dst)
            )
        elif ok and re.fullmatch(r"[A-Za-z]{1,24}", src):
            ok = src.casefold() == "".join(sounds(dst))
        else:
            ok = False
        if not ok or src in manual:
            raise ValueError(
                f"发音表第 {i} 行无效或重复。请填写 拼音=汉字 或 等长词组=同音字"
            )
        manual[src] = (dst, dst)
    return manual


def infer_spelling(lines):
    """Infer explicitly discussed pinyin, never expand arbitrary English words.

    Require a quoted lowercase spelling, a metalinguistic cue and a unique
    tonal reading found in the same work. An explicitly named character
    (e.g. '甲乙的甲') is stronger evidence than a bare one-character hit.
    """
    full = "\n".join(lines)
    if not re.search(r"拼音|哪个字|哪个[‘“\"a-z]|读作|同音|写成|哪一个字", full):
        return {}
    keys = set(re.findall(r"[“‘\"']([a-z]{2,14})[”’\"']", full))
    if not keys or len(keys) > 36:
        return {}
    hits = defaultdict(Counter)
    explicit = defaultdict(Counter)
    for run in HAN.findall(full):
        syllables = sounds(run)
        for i in range(len(run)):
            joined = ""
            for j in range(i, min(i + 5, len(run))):
                joined += syllables[j]
                if joined in keys:
                    word = run[i : j + 1]
                    if i >= 1 and run[i - 1] == "的" and j == i:
                        explicit[joined][word] += 1
                    if j > i:
                        hits[joined][word] += 1
                if len(joined) > 14:
                    break
    out = {}
    for key in sorted(keys):
        words = explicit[key] or hits[key]
        if not words or len({sounds(w, True) for w in words}) != 1:
            continue
        if not explicit[key] and sum(words.values()) < 2:
            continue
        best = words.most_common(1)[0][0]
        out[key] = (best, best)
    return out


def reading_map(plan, text="", infer=True):
    inferred = infer_spelling([x["text"] for x in plan]) if infer else {}
    rules = {key: (*value, "固定短语") for key, value in PHRASES.items()}
    rules.update({k: (*v, "上下文拼音") for k, v in inferred.items()})
    rules.update({k: (*v, "作品发音表") for k, v in parse_readings(text).items()})
    return rules


def compile_readings(plan, text="", infer=True, pins=None):
    """Compile optional @line term=reading entries once for preview and rendering.

    A scoped item overrides the same term at that line only. The saved digest
    binds the ordinal to its speaker and exact source text. Do not silently
    apply a stale rule if a revision inserts or moves lines.
    """
    import hashlib

    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("发音表需要 4096 字以内的纯文本")
    common, local = {}, {}
    for i, raw in enumerate(text.splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        targets = [0]
        if raw.startswith("@"):
            m = re.fullmatch(r"@([1-9][0-9]{0,4}(?:[,，][1-9][0-9]{0,4})*)\s+(.+)", raw)
            if not m:
                raise ValueError(f"发音表第 {i} 行段号格式有误，例如 @2 林晓=林小")
            targets = [int(t) for t in re.split("[,，]", m[1])]
            if any(n > len(plan) for n in targets):
                raise ValueError(f"发音表第 {i} 行指定的段号已超出正文范围")
            raw = m[2].strip()
        try:
            rule = parse_readings(raw)
            if not rule:
                raise ValueError
        except ValueError as exc:
            raise ValueError(
                f"发音表第 {i} 行无效，请填写拼音=汉字或等长同音词组"
            ) from exc
        for n in targets:
            table = local.setdefault(n, {}) if n else common
            if table.keys() & rule.keys():
                raise ValueError(f"发音表第 {i} 行与同一范围的读法重复")
            table.update(rule)
    base = reading_map(plan, "", infer)

    def manual(table):
        return {k: (*v, "作品发音表") for k, v in table.items()}

    base.update(manual(common))
    anchors, lines = {}, []
    for n, row in enumerate(plan, 1):
        extra = local.get(n)
        rules = {**base, **manual(extra)} if extra else base
        line = prepare_line(row["text"], rules)
        if extra:
            missing = extra.keys() - {
                x["source"] for x in line["changes"] if x["origin"] == "作品发音表"
            }
            if missing:
                raise ValueError(
                    f"第 {n} 段未匹配指定读音，请检查原文或重叠词组："
                    + "、".join(sorted(missing))
                )
            speaker = row.get("speaker") or ""
            anchors[str(n)] = hashlib.sha256(
                (speaker + "\0" + row["text"]).encode("utf8")
            ).hexdigest()
        lines.append(line)
    if pins is not None and pins != anchors:
        raise ValueError(
            "限定读音对应的台词或角色已变化，请到“本剧读音”核对段号并重新保存"
        )
    return lines, anchors


def _uncertain_written_sound(source, target):
    """Matching original spelling need not prove a polyphone was read correctly."""
    return sounds(source, True) != sounds(target, True) or any(
        x != y and len(possible(x)) > 1 for x, y in zip(source, target)
    )


def prepare_line(text, rules):
    keys = sorted(rules, key=lambda x: (-len(x), x))
    if not keys:
        return {"source": text, "spoken": text, "reference": text, "changes": []}

    def pattern(key):
        value = re.escape(key)
        if key.isascii():
            return r"(?<![a-zA-Z0-9])" + value + r"(?![a-zA-Z0-9])"
        return value

    original = 0
    cue, ref, changes = [], [], []
    for m in re.finditer("|".join(map(pattern, keys)), text):
        key = m[0]
        spoken, anchor, origin = rules[key]
        cue.append(text[original : m.start()])
        ref.append(text[original : m.start()])
        start = len(plain("".join(ref)))
        ref.append(anchor)
        cue.append(spoken)
        changes.append(
            {
                "source": key,
                "spoken": spoken,
                "anchor": anchor,
                "origin": origin,
                "start": start,
                "end": start + len(anchor),
            }
        )
        original = m.end()
    tail = text[original:]
    return {
        "source": text,
        "spoken": "".join(cue) + tail,
        "reference": "".join(ref) + tail,
        "changes": changes,
    }


def alignment(a, b):
    """Levenshtein path in reference order. Prefer a true match to deleting it."""
    if max(len(a), len(b)) > 1500 or len(a) * len(b) > 500000:
        raise ValueError("单段文本过长，请先分段后再做配音质检")
    rows = [list(range(len(b) + 1))]
    for i, x in enumerate(a):
        new = [i + 1]
        prev = rows[-1]
        for j, y in enumerate(b):
            new.append(min(prev[j] + (x != y), prev[j + 1] + 1, new[j] + 1))
        rows.append(new)
    i, j = len(a), len(b)
    ops = []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i -= 1
            j -= 1
            ops.append(("=" if a[i] == b[j] else "X", i, j))
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            i -= 1
            ops.append(("-", i, j))
        else:
            j -= 1
            ops.append(("+", i, j))
    return rows[-1][-1], ops[::-1]


def _units(text):
    # Compare ordinary spoken cardinal numbers as well as literal Han text.
    def number(m):
        raw = m[0]
        digits = "零一二三四五六七八九"
        if len(raw) > 2 or raw.startswith("0"):
            return "".join(digits[int(c)] for c in raw)
        n = int(raw)
        if n < 10:
            return digits[n]
        return (
            (digits[n // 10] if n >= 20 else "")
            + "十"
            + (digits[n % 10] if n % 10 else "")
        )

    return re.sub("[0-9]+", number, unicodedata.normalize("NFKC", text))


def compare_text(line, recognized):
    clean = plain(recognized)
    source = plain(line["source"])
    raw_edits = alignment(source, clean)[0]
    reference = line["reference"]
    ref = plain(_units(reference))
    pred = plain(_units(recognized))
    a, b = sounds(ref), list(sounds(pred))
    # The written form of a polyphone is compatible with several sounds.
    # Align it but keep a listening flag: a matching character is not proof.
    cost, ops = alignment(a, b)
    match = {i: j for op, i, j in ops if op in ("=", "X")}
    unknown, pronunciation = [], []
    for cue in line["changes"]:
        lo = len(plain(_units(plain(reference)[: cue["start"]])))
        hi = lo + len(cue["anchor"])
        before = cue["source"]
        contiguous = all(
            i in match and match[i] == match.get(lo, -2) + (i - lo)
            for i in range(lo, hi)
        )
        if not contiguous:
            pronunciation.append(before)
            continue
        guess = pred[match[lo] : match[lo] + hi - lo]
        anchor = cue["anchor"]
        if guess == anchor:
            continue
        if (
            guess == before
            and HAN.fullmatch(before)
            and _uncertain_written_sound(before, anchor)
        ):
            unknown.append(before)
            b[match[lo] : match[lo] + len(anchor)] = a[lo:hi]
        elif sounds(guess, True) != sounds(anchor, True):
            pronunciation.append(before)
    cost, ops = alignment(a, b)
    missing, weak, extra, critical, substitutions = [], [], [], [], []
    for op, block in groupby(ops, lambda t: t[0]):
        part = list(block)
        if op == "=":
            continue
        if op == "+":
            if len(part) >= 3 or any(pred[j] in PROTECTED for _, _, j in part):
                extra.append("".join(pred[j] for _, _, j in part))
            continue
        words = "".join(ref[i] for _, i, _ in part)
        pos = part[0][1]
        important = "".join(ref[i] for _, i, _ in part if ref[i] in PROTECTED)
        if op == "X":
            substitutions.append(
                {
                    "start": pos,
                    "text": words,
                    "heard": "".join(pred[j] for _, _, j in part),
                }
            )
        if important:
            critical.append({"start": pos, "text": words})
        if op == "-":
            edge = pos == 0 or pos + len(part) == len(a)
            item = {"text": words, "start": pos, "end": pos + len(part), "edge": edge}
            if len(part) >= (2 if edge else 3) or important or len(ref) <= 4:
                missing.append(item)
            else:
                weak.append(item)
    return {
        "chars": len(source),
        "units": len(a),
        "edits": raw_edits,
        "sound_edits": cost,
        "missing": missing,
        "weak": weak,
        "extra": extra,
        "critical": critical,
        "substitutions": substitutions,
        "pronunciation": pronunciation,
        "ambiguous": unknown,
        "empty": not clean,
        "unreliable": bool(len(a) > 6 and cost / max(1, len(a)) > 0.38 and not missing),
    }


def acoustics(samples, sr=RATE):
    """Relative activity, pitch and transient warnings, never a perceptual rating."""
    from scipy.signal import resample_poly

    x = np.asarray(samples, np.float32)
    if (
        x.ndim != 1
        or not x.size
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) < 1e-5
    ):
        raise ValueError("质检音频须为有效的非静音单声道")
    if x.size > sr * 600:
        raise ValueError("单段超过十分钟，请先分段")
    n = max(1, round(sr * 0.01))
    y = np.pad(x, (0, (-len(x)) % n)).reshape(-1, n)
    db = 10 * np.log10((y * y).mean(1) + 1e-12)
    level = float(np.percentile(db, 95))
    gate = max(-58.0, level - 30.0)
    active = np.nonzero(db > gate)[0]
    if active.size == 0:
        raise ValueError("音频有效音量过低，请复听")
    # A quiet stretch may include audible breaths. Measure it separately
    # from absolute silence and do not treat it as proof of a dropped word.
    strong_frames = np.flatnonzero(db > max(-58., level - 20.))
    internal_gap = 0.
    if strong_frames.size >= 24:
        internal_gap = float(np.max(np.diff(strong_frames)[11:-11]) - 1) / 100
    # Short, detached, high-frequency hiss after a completed syllable.
    tail = False
    end = int(active[-1])
    left = end
    while left > 0 and db[left - 1] > gate:
        left -= 1
    if (
        2 <= end - left + 1 <= 11
        and left >= 4
        and np.max(db[left - 4 : left]) < gate + 2
    ):
        last = y[left : end + 1]
        cross = np.mean((last[:, 1:] * last[:, :-1]) < 0, axis=1) * sr / 2
        tail = bool(
            np.median(cross) > 3400
            and max(db[left : end + 1]) > level - 24
            and np.any(db[: left - 4] > gate)
        )
    # 40 ms autocorrelation, speech-like peaks between 75 and 450 Hz.
    div = math.gcd(sr, 8000)
    small = resample_poly(x, 8000 // div, sr // div).astype(np.float64)
    hz = []
    if len(small) >= 320:
        frames = np.lib.stride_tricks.sliding_window_view(small, 320)[::160]
        frames = frames[np.mean(frames**2, axis=1) > 10 ** ((level - 23) / 10)]
        for off in range(0, len(frames), 256):
            f = frames[off : off + 256]
            f = (f - f.mean(axis=1, keepdims=True)) * np.hanning(320)
            ac = np.fft.irfft(np.abs(np.fft.rfft(f, n=640)) ** 2, n=640)[:, :109]
            ac /= np.maximum(ac[:, :1], 1e-8)
            local = (ac[:, 1:-1] >= ac[:, :-2]) & (ac[:, 1:-1] > ac[:, 2:])
            quality = np.where(local[:, 17:], ac[:, 18:-1], -1.0)
            lag = np.argmax(quality, axis=1) + 18
            strong = np.max(quality, axis=1) >= 0.42
            hz.extend((8000 / lag[strong]).tolist())
    peak = float(np.max(np.abs(x)))
    return {
        "seconds": round(len(x) / sr, 4),
        "level": round(level, 2),
        "peak": round(peak, 5),
        "near_full": int(np.count_nonzero(np.abs(x) >= 0.9999)),
        "pitch": round(float(np.median(hz)), 1) if len(hz) >= 4 else None,
        "top_hz": round(float(np.percentile(hz, 85)), 1) if len(hz) >= 4 else None,
        "tail": tail,
        "active": round(float(active.size) * 0.01, 3),
        "internal_gap": round(internal_gap, 2),
    }


def voice_norms(plan, evidence):
    grouped = defaultdict(list)
    for row, ev in zip(plan, evidence):
        grouped[row["voice"]].append((row["intensity"], ev["audio"]))
    norms = {}
    for voice, data in grouped.items():
        low = [a for v, a in data if v <= 0.60]
        group = low if len(low) >= 2 else [a for _, a in data]
        norms[voice] = {"n": len(group)}
        for k in ("top_hz", "level"):
            vals = [q[k] for q in group if q.get(k) is not None]
            norms[voice][k] = median(vals) if len(vals) >= 2 else None
    return norms


def delta_pitch(x, y):
    if not x or not y:
        return 0.0
    return round(12 * math.log2(x / y), 2)


def intensity_risk(plan, index, analysis, norm):
    row = plan[index]
    intensity = row["intensity"]
    emotion = row["emotion"]
    if (
        row["speaker"] == "narrator"
        or emotion in ("neutral", "melancholic", "sad")
        or intensity < 0.60
    ):
        return None
    context = row.get("delivery", "") + " " + row.get("reason", "")
    if index and plan[index - 1]["speaker"] == "narrator":
        context += " " + plan[index - 1]["text"][-42:]
    quiet = re.search(
        "低声|放轻声音|轻声|声音.{0,4}抖|压低|轻轻地说|很轻|小声说|强忍|含着泪|抹了把脸",
        context,
    )
    recent = [
        x for x in plan[max(0, index - 4) : index] if x["speaker"] == row["speaker"]
    ]
    same = any(x["emotion"] == emotion and x["intensity"] >= 0.70 for x in recent)
    semitones = delta_pitch(analysis.get("top_hz"), norm.get("top_hz"))
    rise = analysis["level"] - norm["level"] if norm.get("level") is not None else 0.0
    hard = analysis["near_full"] >= max(4, analysis["seconds"] * 2)
    evidence = []
    if quiet:
        evidence.append("情境要求收声")
    if same:
        evidence.append("同角色连续高强度")
    if rise >= 3.5:
        evidence.append(f"短时电平高出 {rise:.1f} dB")
    if semitones >= 4:
        evidence.append(f"基频高出 {semitones:.1f} 半音")
    if hard:
        evidence.append(f"近满幅 {analysis['near_full']} 点")
    if intensity >= 0.8:
        evidence.append("计划强度偏高")
    if not evidence or (intensity < 0.7 and not quiet and not (rise >= 6 and hard)):
        return None
    if intensity < 0.8 and not quiet and not hard and rise < 3.5 and semitones < 4:
        return None
    if quiet:
        goal = 0.43
    elif emotion == "happy":
        goal = 0.55 if same else 0.59
    elif emotion == "angry":
        goal = 0.62
    else:
        goal = 0.56
    return {
        "initial": intensity,
        "target": round(min(intensity - 0.08, goal), 2),
        "reasons": evidence,
        "relative_db": round(rise, 2),
        "semitones": semitones,
    }


def evidence(line, transcription, acoustic):
    return {
        "asr": transcription,
        "text": compare_text(line, transcription["text"]),
        "audio": acoustic,
    }


def objectives(line, ev, risk):
    """Decide once on the original. All trials must beat this same baseline."""
    check = ev["text"]
    goals = {}
    if check["empty"] or check["unreliable"]:
        return goals
    if check["missing"]:
        goals["missing"] = [m["text"] for m in check["missing"]]
    if line["changes"] and (
        check["pronunciation"]
        or check["ambiguous"]
        or any(m["origin"] == "作品发音表" for m in line["changes"])
    ):
        goals["pronunciation"] = [m["source"] for m in line["changes"]]
    if risk:
        goals["intensity"] = risk
    if ev["audio"]["tail"]:
        goals["tail"] = True
    return goals


def listening_goals(plan, rows):
    """Look for compound evidence in original Breeze recordings, before retries.

    A lone recognition mismatch or a derived replay never supplies corroboration.
    An explicit reading takes precedence. Leave isolated errors for listening.
    """
    findings = [{} for _ in rows]
    occurrences = defaultdict(list)
    for n, (item, row) in enumerate(zip(plan, rows, strict=True)):
        if "source_index" in row or item.get("replay_of") or item.get("manual_acting"):
            continue
        before = row["before"]
        ev = before["evidence"]
        check, audio = ev["text"], ev["audio"]
        if check["empty"] or check["unreliable"]:
            continue
        line = row["line"]
        gap = audio.get("internal_gap", 0.)
        seconds = max(.01, audio["seconds"])
        scene = item.get("voice_scene") or {}
        cue = " ".join(str(item.get(key, "")) for key in ("delivery", "reason", "intention"))
        expressive_pause = (
            "…" in item["text"] or "——" in item["text"] or "..." in item["text"]
            or item.get("action") or item.get("pauses") or item["speaker"] == "narrator"
            or scene.get("state", "plain") != "plain"
            or scene.get("channel", "live") not in ("live", "record")
            or re.search(r"沉默|停顿|顿一顿|停了|停住|停一下|犹豫|迟疑|哽咽|喘|吸气|忍泪|气声|欲言又止|哑住", cue)
        )
        if (not expressive_pause and not check["missing"] and 6 <= check["units"] <= 24
                and gap >= 1.3 and gap / seconds >= .30 and audio["active"] / seconds < .50):
            findings[n]["pacing"] = {"gap": gap, "active": audio["active"]}
        if (line["changes"] or check["missing"] or check["critical"] or check["extra"]
                or check["sound_edits"] / max(1, check["units"]) > .20):
            continue
        ref = plain(_units(line["reference"]))
        for fragment in check["substitutions"]:
            pos, word = fragment["start"], fragment["text"]
            if (len(word) != 1 or not HAN.fullmatch(word) or not HAN.fullmatch(fragment["heard"])
                    or possible(word).intersection(possible(fragment["heard"]))
                    or word in PROTECTED or word in "呢啊呀哦嗯啦呗嘛吗吧了的儿"):
                continue
            # A weak syllable as well as an unrelated substitution is a reason
            # to audition a new take. Selection still requires a paired gain.
            if (any(q["text"] != "儿" for q in check["weak"])
                    and check["units"] >= 8):
                findings[n].setdefault("diction", {})[pos] = word
            for start in (pos - 1, pos):
                pair = ref[start:start + 2]
                if start < 0 or len(pair) != 2 or not HAN.fullmatch(pair):
                    continue
                if pair not in line["source"] or not before.get("sha256"):
                    continue
                occurrences[(pair, pos - start)].append((n, pos, before["sha256"], fragment["heard"]))
    for (pair, offset), hits in occurrences.items():
        if len({h[2] for h in hits}) < 2 or len({h[3] for h in hits}) < 2:
            continue
        for n, pos, _, _ in hits:
            findings[n].setdefault("diction", {})[pos] = pair[offset]
    for finding in findings:
        if "diction" in finding:
            finding["diction"] = [{"start": pos, "text": word}
                                   for pos, word in sorted(finding["diction"].items())]
    return findings


def attention(ev):
    """Warnings are for listening. A recognizer cannot certify a polyphone's tone."""
    result = []
    t = ev["text"]
    if t["empty"] or t["unreliable"]:
        return ["转写为空或可信度不足，请逐字复听"]
    for k, label in (
        ("missing", "疑似漏读"),
        ("critical", "数字、否定或顺序词有差异"),
        ("weak", "短字词待核"),
    ):
        if t[k]:
            result.append(label + " " + "、".join(x["text"] for x in t[k]))
    if t["extra"]:
        result.append("疑似多读 " + "、".join(t["extra"]))
    if t["pronunciation"]:
        result.append("读音线索冲突 " + "、".join(t["pronunciation"]))
    if t["ambiguous"]:
        result.append("多音字需听辨 " + "、".join(t["ambiguous"]))
    if t["substitutions"]:
        result.append(
            "转写异音待核 "
            + "、".join(x["text"] + "→" + x["heard"] for x in t["substitutions"])
        )
    if ev["audio"]["tail"]:
        result.append("句尾疑似短促杂音")
    return result


def split_reading(spoken, number, gap=None):
    """At most one cut at an existing boundary, never discard text."""
    cuts = []
    for m in re.finditer(r"[。！？!?；;，,：:]+[”’」』\"]*", spoken):
        pos = m.end()
        if min(len(plain(spoken[:pos])), len(plain(spoken[pos:]))) < 3:
            continue
        boundary = m[0][0] in "。！？!?；;"
        left_gap = gap and gap[0].get("start") == 0
        distance = pos if left_gap else len(spoken) - pos
        if gap and not gap[0]["edge"]:
            distance = abs(len(plain(spoken[:pos])) - gap[0]["start"])
        cuts.append((int(not boundary and number == 1), distance, pos))
    if not cuts:
        return [spoken]
    pos = min(cuts)[-1]
    return [spoken[:pos], spoken[pos:]]


def pronunciation_prompt(line, previous=None):
    """Use an explicit IndexTTS2 tone only if the first whole-word cue conflicted."""
    if not previous:
        return line["spoken"]
    conflicts = set(previous["evidence"]["text"]["pronunciation"])
    rules = {}
    for change in line["changes"]:
        src = change["source"]
        spoken = change["spoken"]
        anchor = change["anchor"]
        if src in conflicts and HAN.fullmatch(spoken):
            syllables = sounds(anchor, True)
            if all(re.fullmatch("[a-zvü]+[1-5]", s) for s in syllables):
                spoken = " ".join(syllables)
        rules[src] = (spoken, anchor, change["origin"])
    return prepare_line(line["source"], rules)["spoken"]


def retry_intensity(goal, before, previous):
    """If the retry pushed the voice harder, move away from the rejected setting."""
    target = goal["target"]
    if previous:
        a = before["audio"]
        b = previous["evidence"]["audio"]
        rebound = b["level"] > a["level"] + 1 or b["near_full"] > max(
            a["near_full"] * 1.35, a["near_full"] + 10
        )
        if rebound:
            return max(0.36, target - 0.10)
        # If the first reduction was insufficient, ease back one smaller step.
        if not measured_relief(a, b) and a["level"] - b["level"] < 3.0:
            return max(0.36, target - 0.05)
    return min(goal["initial"] - 0.05, target + 0.04)


def measured_relief(a, b):
    return (
        round(a["level"] - b["level"], 2) >= 0.8
        or delta_pitch(a["top_hz"], b["top_hz"]) >= 1.0
        or a["near_full"] - b["near_full"] >= max(4, 0.30 * a["near_full"])
    )


def trial(original, line, ev, goals, number, previous=None):
    """Change cues only, never speaker, text for subtitles, or the emotion category."""
    import hashlib

    if number not in (1, 2) or not goals:
        raise ValueError("无有效重合成任务")
    spoken = line["source"]
    breeze = original.get("backend") == "breeze"
    if "pronunciation" in goals:
        # Never send IndexTTS's numbered pinyin to Breeze as literal speech.
        spoken = line["reference"] if breeze else pronunciation_prompt(line, previous)
    performance = original["performance"].copy()
    if "missing" in goals or "tail" in goals:
        parts = split_reading(spoken, number, ev["text"]["missing"])
    elif (breeze and number == 2 and previous and not previous.get("accepted")
          and "pronunciation" in goals and "pacing" not in goals
          and original.get("speaker") != "narrator" and len(plain(spoken)) >= 16
          and not performance.get("action") and not performance.get("pauses")
          and any(c["source"] == c["spoken"] for c in line["changes"])):
        # A literal reading cue can ask for clearer articulation without a
        # change in spelling. Only split a failed long take at punctuation.
        parts = split_reading(spoken, 2)
        protected = [c["anchor"] for c in line["changes"]] + performance.get("emphasis", [])
        if any(w and w in spoken and not any(w in t for t in parts) for w in protected):
            parts = [spoken]
    else:
        parts = [spoken]
    if "intensity" in goals:
        target = goals["intensity"]["target"]
        if number == 2:
            target = retry_intensity(goals["intensity"], ev, previous)
        performance["intensity"] = round(target, 2)
    if breeze and ("pacing" in goals or "diction" in goals or "pronunciation" in goals):
        if "pacing" in goals:
            # Keep short replies in one performance to avoid a voice change at a splice.
            performance["delivery"] = "起句用清楚的实声，前后两句自然衔接，稍作短停，尾音说完整"
            if number == 2:
                performance["delivery"] = "像和身边人说话，一口气连贯说完，起句放慢一点，末字落稳"
                performance["speed"] = min(.92, performance.get("speed", 1.))
                lead = re.split(r"[。！？，,；、：!?]", spoken, maxsplit=1)[0].strip()
                if 2 <= len(lead) <= 5:
                    performance["emphasis"] = list(dict.fromkeys([lead, *performance.get("emphasis", [])]))[:2]
        elif original.get("speaker") != "narrator":
            cue = performance.get("delivery", "").rstrip("。， ")
            performance["delivery"] = (cue + "，" if cue else "") + "字头清楚，收尾说完整"
            performance["speed"] = min(.96, performance.get("speed", 1.))
        if "pronunciation" in goals and original.get("speaker") != "narrator":
            targets = [q["anchor"] for q in line["changes"] if q["anchor"] in spoken]
            performance["emphasis"] = list(dict.fromkeys(targets + performance.get("emphasis", [])))[:2]
    requests = []
    base_performance = performance
    for i, part in enumerate(parts):
        performance = base_performance.copy()
        seed = original["seed"]
        if (
            len(parts) > 1
            or number == 2
            or (part == original["text"] and (performance == original["performance"] or breeze))
        ):
            s = f"{SEED_SCHEME}/{seed}/{number}/{i}"
            seed = int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
        if breeze:
            seed %= 2**31
            if part != original["text"]:
                # After resegmentation, offsets are no longer in the original sentence.
                for key in ("pauses", "action", "action_offset"):
                    performance.pop(key, None)
                performance["emphasis"] = [w for w in base_performance.get("emphasis", []) if w in part]
                if len(parts) > 1 and "pronunciation" in goals and original.get("speaker") != "narrator":
                    performance["emphasis"] = [w for w in original["performance"].get("emphasis", []) if w in part]
                    anchors = [c["anchor"] for c in line["changes"] if c["anchor"] in part]
                    performance["emphasis"] = list(dict.fromkeys(anchors + performance["emphasis"]))[:2]
                    soft = performance.get("emotion") in ("neutral", "happy") and performance.get("intensity", 1.) <= .45
                    performance["delivery"] = (
                        "自然说话，吐字从容，字音饱满，语气温和，末字落稳" if soft
                        else "延续原来的情绪，像当面说话，起音清楚，短句连贯，末字说完整"
                    )
                    performance["speed"] = min(.91, performance.get("speed", 1.))
            if "intensity" in goals:
                performance["delivery"] = "音量放轻，克制自然，保持原来的表达意图"
        requests.append(dict(original, text=part, performance=performance, seed=seed))
    return requests


def _positions(items):
    return {(q["start"], q["text"]) for q in items}


def adjudicate(before, after, goals):
    """Strictly local paired decision. No reward for just lowering a parameter."""
    old, new = before["text"], after["text"]
    x, y = before["audio"], after["audio"]
    reject, improved = [], []
    if new["empty"] or new["unreliable"] or old["empty"] or old["unreliable"]:
        reject.append("转写不足以核实改动")
    if new["missing"]:
        reject.append("仍有或新增疑似漏读")
    if _positions(new["weak"]) - _positions(old["weak"]):
        reject.append("出现新的短字词缺失")
    if _positions(new["critical"]) - _positions(old["critical"]):
        reject.append("新增数字、顺序词或否定词差异")
    if Counter(new["extra"]) - Counter(old["extra"]):
        reject.append("出现疑似多读")
    if new["sound_edits"] > old["sound_edits"]:
        reject.append("音节差异增加")
    elif _positions(new["substitutions"]) - _positions(old["substitutions"]):
        reject.append("原本读对的位置出现新异音")
    if new["pronunciation"]:
        reject.append("指定读音与转写仍有冲突")
    if y["tail"]:
        reject.append("句尾仍有疑似杂音")
    if "diction" in goals:
        unresolved = _positions(new["substitutions"]) & _positions(goals["diction"])
        if unresolved or new["sound_edits"] >= old["sound_edits"]:
            reject.append("目标字音仍有差异，或音节差异未减少")
        else:
            improved.append("目标字音的转写分歧已消除，音节差异减少")
    if "pacing" in goals:
        old_gap, new_gap = x.get("internal_gap", 0.), y.get("internal_gap")
        if (new_gap is None or new_gap > 1.1 or old_gap - new_gap < .35
                or y["active"] < x["active"] * .80):
            reject.append("长停顿没有明确改善，或有效发声明显缩短")
        else:
            improved.append(f"句内低能量间隔从 {old_gap:.2f} 秒缩短至 {new_gap:.2f} 秒")
        # Subtracting only the longest gap miscounts smaller pauses as speech.
        # Compare voiced activity under the same bound, and independently guard
        # total timing and residual dead air when a pause is the repair target.
        ratio = y["active"] / max(.01, x["active"])
        if (y["seconds"] > x["seconds"] * 1.5
                or y["seconds"] - y["active"] >= x["seconds"] - x["active"]):
            reject.append("总时长过长或非发声时间未减少")
    else:
        ratio = y["seconds"] / max(0.01, x["seconds"])
    if not 0.65 <= ratio <= (2.25 if "missing" in goals else 1.5):
        reject.append("时长变化异常")
    level_drop = round(x["level"] - y["level"], 2)
    pitch_drop = delta_pitch(x["top_hz"], y["top_hz"])
    if level_drop < -2.5 or level_drop > 9 or y["level"] < -42:
        reject.append("音量变化过大或过低")
    if y["near_full"] > max(x["near_full"] * 1.35, x["near_full"] + 10):
        reject.append("近满幅采样点明显增加")
    if "missing" in goals:
        if new["sound_edits"] >= old["sound_edits"]:
            reject.append("缺失内容没有得到转写支持")
        elif not new["missing"]:
            improved.append("缺字复核通过 " + "、".join(goals["missing"]))
    if "pronunciation" in goals and not new["pronunciation"]:
        if new["ambiguous"]:
            reject.append("已按提示重读，转写仍无法区分目标读音，请复听候选")
        elif old["pronunciation"] or old["ambiguous"]:
            improved.append("原读音分歧已消除，转写与指定读法相容")
        elif not any(k in goals for k in ("missing", "intensity", "tail", "diction", "pacing")):
            reject.append("重读前后转写均相容，缺少改善依据，可在复听后手选")
    if "intensity" in goals:
        lowered = measured_relief(x, y)
        if not lowered or level_drop < -1 or pitch_drop < -2.5:
            reject.append("缺少强度缓和的声学证据或另一项明显反升")
        else:
            improved.append(
                f"短时电平 {x['level']:.1f}→{y['level']:.1f} dBFS，"
                f"高位基频 {x['top_hz'] or '—'}→{y['top_hz'] or '—'} Hz，"
                f"近满幅点 {x['near_full']}→{y['near_full']}"
            )
    if "tail" in goals and not y["tail"]:
        improved.append("未再检出句尾独立高频短音")
    if not reject and not improved:
        reject.append("没有可验证的改善")
    return {
        "accepted": not reject,
        "reasons": reject or improved,
        "improvements": improved,
        "attention": attention(after),
    }
