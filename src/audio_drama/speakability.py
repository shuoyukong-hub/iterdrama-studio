"""Reproducible script and performance-plan measurements, independent of model scores."""

from collections import Counter
import math
import re

from .error_metrics import detect_long_dialogue
from .review_protocol import indexed_segments

# Flag explicit stage directions only. Ordinary parenthetical speech is not an error.
DIRECTION = re.compile(
    r"[（(【\[]\s*(?:动作|音效|停顿|沉默|低声|小声|提高音量|叹气|叹息|哽咽|笑着|哭着|"
    r"转身|抬头|低头|摇头|点头|敲门|脚步声|背景音|旁白|SFX|BGM)[^）)】\]\n]{0,40}[）)】\]]",
    re.IGNORECASE,
)


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def measure(story):
    data = story.as_dict() if hasattr(story, "as_dict") else story
    rows = indexed_segments(data)
    cast = {c["name"] for c in data.get("characters", []) if c.get("name")}
    lengths = []
    speakers = Counter()
    long_lines = {item["segment"] for item in detect_long_dialogue(rows)}
    findings = []
    numbers = []
    runs = []
    previous = None
    run = []
    def close_run():
        if len(run) > 1 and sum(len(x["text"]) for x in run) > 40:
            runs.append(dict(speaker=run[0]["speaker"], characters=sum(len(x["text"]) for x in run),
                             segment_ids=[x["segment_id"] for x in run]))
        run.clear()
    for index, row in enumerate(rows, 1):
        flags = []
        speaker, text = row.get("speaker", ""), row["text"]
        if re.search(r"\d|[零〇一二三四五六七八九十百千万两]+(?:点|分|时|秒|[年月日]|元|号|次|圈|个|位|张|枚)", text):
            numbers.append(row["segment_id"])
        if previous != speaker or row["type"] != "dialogue":
            close_run()
        previous = speaker if row["type"]=="dialogue" else None
        if row["type"] == "dialogue":
            run.append(row)
            lengths.append(len(text))
            if not speaker or speaker not in cast or speaker in ("旁白", "narrator"):
                flags.append("invalid_speaker")
            else:
                speakers[speaker] += 1
            if index in long_lines:
                flags.append("long_dialogue")
            if DIRECTION.search(text):
                flags.append("stage_direction")
        elif row["type"] != "narration" or speaker != "narrator":
            flags.append("invalid_speaker")
        if not text.strip():
            flags.append("empty")
        if flags:
            findings.append(
                dict(index=index, segment_id=row["segment_id"], flags=flags)
            )
    close_run()
    try:
        from pypinyin import lazy_pinyin, Style
        readings = {}
        for name in sorted(cast):
            phonetic = tuple(lazy_pinyin(name,style=Style.TONE3,neutral_tone_with_five=True))
            readings.setdefault(phonetic,[]).append(name)
        homophones = [v for v in readings.values() if len(v)>1]
    except ImportError:
        homophones = None
    counts = Counter(flag for row in findings for flag in row["flags"])
    total = sum(len(row["text"]) for row in rows)
    n = len(lengths)
    return dict(
        schema="speakability-v1",
        segments=len(rows),
        characters=total,
        dialogue_segments=n,
        dialogue_characters=sum(lengths),
        dialogue_share=ratio(sum(lengths), total),
        mean_length=ratio(sum(lengths), n),
        p95_length=sorted(lengths)[math.ceil(0.95 * n) - 1] if n else None,
        max_length=max(lengths, default=None),
        long_count=len(long_lines),
        long_rate=ratio(len(long_lines), n),
        direction_count=counts["stage_direction"],
        direction_rate=ratio(counts["stage_direction"], n),
        invalid_count=counts["invalid_speaker"],
        invalid_rate=ratio(counts["invalid_speaker"], len(rows)),
        empty_count=counts["empty"],
        declared_roles=len(cast),
        speaking_roles=len(speakers),
        role_coverage=ratio(len(speakers), len(cast)),
        missing_roles=sorted(cast - set(speakers)),
        turns_by_role=dict(speakers),
        findings=findings,
        consecutive_long_runs=runs,
        reading_check_ids=numbers,
        homophone_roles=homophones,
    )


def plan_metrics(story, plan, voices):
    """Compare only aligned rows. Planned voice IDs and intensities are not measured audio."""
    if not plan:
        return None
    rows = indexed_segments(story)
    aligned = matched = 0
    previous = {}
    deltas = []
    for index, (row, item) in enumerate(zip(rows, plan), 1):
        if item.get("index") != index or any(
            item.get(k) != row[k] for k in ("text", "type", "speaker")
        ):
            continue
        aligned += 1
        speaker = row["speaker"]
        if voices.get(speaker) and item.get("voice") == voices[speaker]:
            matched += 1
        value = item.get("intensity")
        if (
            row["type"] == "dialogue"
            and isinstance(value, (float, int))
            and 0 <= value <= 1
        ):
            if speaker in previous:
                deltas.append(abs(value - previous[speaker]))
            previous[speaker] = value
    return dict(
        plan_rows=len(plan),
        aligned=aligned,
        voice_matches=matched,
        voice_match_rate=ratio(matched, len(rows)),
        intensity_pairs=len(deltas),
        mean_intensity_change=round(sum(deltas) / len(deltas), 6) if deltas else None,
    )
