"""Publish anonymized-by-path listening copies and diagnostics for run_voice_review."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / k) for k in ("desktop", "src")
]
from dialogue.speech_review import pronunciation_prompt
from voice_quality import listen_candidate
from assets.index_backend import emotion_vector
from studio_data import digest, display, read, save

RATE = 32000
ROLES = {
    "missing": "漏读",
    "pronunciation": "读音",
    "intensity": "强度",
    "tail": "尾音",
}
SIDES = {"before": "优化前", "after": "优化后"}


def need(condition, label):
    if not condition:
        raise ValueError(label)


def checksum(p):
    return sha256(p.read_bytes()).hexdigest()


def write_table(rows, path):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # Source dialogue can begin with spreadsheet formula syntax.
            writer.writerow(
                {
                    k: (
                        "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for k, v in row.items()
                }
            )


def master(src, dest, record):
    need(re.fullmatch("[0-9a-f]{64}[.]wav", record["file"]), "无效成品文件名")
    path = src / record["file"]
    need(checksum(path) == record["sha256"], "整剧哈希不一致")
    info = sf.info(path)
    y, sr = sf.read(path, dtype="float32")
    need(
        info.subtype == "PCM_16"
        and sr == RATE
        and y.ndim == 1
        and len(y) > RATE // 2
        and np.max(np.abs(y)) < 0.971
        and int(round(record["duration"] * RATE)) == len(y),
        "成品编码或峰值异常",
    )
    pos = 0
    for rec in record["records"]:
        need(
            rec["start_sample"] == pos and rec["end_sample"] == pos + rec["samples"],
            "片段边界不连续",
        )
        sub = y[pos : rec["end_sample"]]
        need(np.max(np.abs(sub)) > 0.001, "片段静音")
        pos = rec["end_sample"] + rec["inserted_samples"]
        need(not np.any(y[rec["end_sample"] : pos]), "间隔异常")
    need(pos == len(y), "音频覆盖有缺失")
    loud = pyln.Meter(RATE).integrated_loudness(y)
    need(np.isfinite(loud), "响度异常")
    shutil.copyfile(path, dest)
    need(checksum(dest) == record["sha256"], "监听文件哈希不一致")
    return dict(
        path=dest.parent.name + "/" + dest.name,
        seconds=round(len(y) / RATE, 5),
        lufs=round(float(loud), 3),
        peak=round(float(np.max(np.abs(y))), 5),
        samples=len(y),
        sha256=record["sha256"],
    )


def detail(ev):
    x, t = ev["audio"], ev["text"]
    return dict(
        transcript=ev["asr"]["text"],
        edits=t["sound_edits"],
        raw=t["edits"],
        level=x["level"],
        top=x["top_hz"],
        full=x["near_full"],
        seconds=x["seconds"],
        missing=[m["text"] for m in t["missing"]],
        pronunciation=t["pronunciation"],
    )


def waveform(chunk):
    y = np.abs(chunk.astype("float32"))
    k = max(1, (len(y) + 149) // 150)
    return [
        int(v) for v in np.max(np.pad(y, (0, k * 150 - len(y))).reshape(150, k), axis=1)
    ]


def render_report(books, dest, notes=None):
    html = Path(__file__).with_name("voice_compare.html").read_text(encoding="utf8")
    payload = (
        json.dumps(
            dict(books=books, notes=notes or {}),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    need(html.count("__PAYLOAD__") == 1, "试听页面模板异常")
    (dest / "打开优化前后对比.html").write_text(
        html.replace("__PAYLOAD__", payload), encoding="utf8"
    )


def export(root, dest, notes=None):
    root = root.resolve()
    dest = dest.resolve()
    need(
        root != dest and root not in dest.parents and dest not in root.parents,
        "请指定独立导出目录",
    )
    marker = read(root / "run.json")
    need(marker.get("study") == "T1-A2-voice-review", "源目录格式不符")
    audio = dest / "录音"
    records = dest / "质检记录"
    for folder in (audio, records):
        folder.mkdir(parents=True, exist_ok=True)
    books, lines, attempts, overview = [], [], [], []
    save(records / "批次.json", marker)
    for src in sorted(root.glob("S[0-9][0-9]")):
        tid = src.name
        result = read(src / "result.json")
        q = result["audio"]["quality"]
        rid = q["report"]
        need(q["completed"] and re.fullmatch("[0-9a-f]{64}", rid), "缺少完整报告")
        report = read(src / ("review-" + rid + ".json"))
        inputs = read(src / "verified.json")
        need(
            digest(report) == rid
            and report["plan"] == inputs["plan"]
            and inputs["segments"] == len(report["rows"]),
            "计划或记录已变化",
        )
        originals = [row["before"]["requests"][0] for row in report["rows"]]
        need(inputs["requests"] == digest(originals), "基线请求不一致")
        title = result["title"]
        save(
            records / (tid + "-完整记录.json"),
            dict(verified=inputs, report_id=rid, report=report),
        )
        book = dict(id=tid, title=title, summary=q["summary"], rows=[])
        waves = {}
        totals = dict(units=0, chars=0, raw0=0, raw1=0, sound0=0, sound1=0)
        for k, suffix in SIDES.items():
            destfile = audio / (tid + "-" + suffix + ".wav")
            book[k] = master(src, destfile, report[k])
            waves[k] = sf.read(destfile, dtype="int16")[0]
            need(len(report[k]["records"]) == len(originals), "整剧段数不符")
        for i, row in enumerate(report["rows"]):
            orig = row["before"]
            req = originals[i]
            seq = row["attempts"]
            best = seq[row["accepted_round"] - 1] if row["accepted_round"] else orig
            need(
                row["index"] == i + 1
                and req["text"] == row["line"]["source"]
                and best["key"] == row["selected"]
                and orig["key"] == digest(req)
                and sum(bool(a["accepted"]) for a in seq) == int(best is not orig)
                and (not seq or (best is orig or seq[-1] is best and best["accepted"])),
                "选择或索引不一致",
            )
            goals = row["goals"]
            for attempt in [orig] + seq:
                k = attempt["key"]
                need(re.fullmatch("[0-9a-f]{64}", k), "无效片段键")
                need(
                    checksum(src / "cache" / (k + ".wav")) == attempt["sha256"],
                    "片段已变更",
                )
                need(
                    "".join(part["text"] for part in attempt["requests"])
                    == (
                        pronunciation_prompt(
                            row["line"], seq[0] if attempt.get("number") == 2 else None
                        )
                        if "pronunciation" in goals and attempt is not orig
                        else req["text"]
                    ),
                    "重配拼读内容异常",
                )
                for part in attempt["requests"]:
                    meta = read(src / "cache" / (digest(part) + ".json"))
                    need(
                        part == meta["request"]
                        and meta["sha256"]
                        == checksum(src / "cache" / (digest(part) + ".wav"))
                        and all(
                            req[k] == part[k]
                            for k in ("model", "backend", "voice", "reference_sha256")
                        )
                        and part["performance"]["emotion"]
                        == req["performance"]["emotion"],
                        "音色或请求不符",
                    )
            speaker = display(row["speaker"])
            a, b = orig["evidence"], best["evidence"]
            totals["units"] += a["text"]["units"]
            totals["chars"] += a["text"]["chars"]
            names = "、".join(ROLES[g] for g in goals)
            status = "采用" if best is not orig else "回滚" if seq else "沿用"
            val = dict(
                index=i + 1,
                speaker=speaker,
                text=req["text"],
                cues=row["line"]["changes"],
                names=names,
                goals=goals,
                decision=status,
                attention=row["attention"],
                attempts=[],
            )
            for j, (side, clip) in enumerate((("before", orig), ("after", best))):
                rec = report[side]["records"][i]
                need(rec["key"] == clip["key"], "音轨与保留片段不对应")
                lo, hi = rec["start_sample"], rec["end_sample"]
                raw = sf.read(src / "cache" / (clip["key"] + ".wav"), dtype="float32")[
                    0
                ]
                seg = waves[side][lo:hi]
                gain = report[side]["gain"]
                need(
                    len(raw) == len(seg)
                    and np.max(np.abs(raw[160:-160] * gain - seg[160:-160] / 32768.0))
                    < 0.000065,
                    "整剧与源片段的内部采样不一致",
                )
                ev = clip["evidence"]
                totals["raw" + str(j)] += ev["text"]["edits"]
                totals["sound" + str(j)] += ev["text"]["sound_edits"]
                val[side] = dict(
                    start=lo / RATE,
                    end=hi / RATE,
                    wave=waveform(seg),
                    intensity=clip["requests"][0]["performance"]["intensity"],
                    **detail(ev),
                )
            for cand in seq:
                params = cand["requests"][0]["performance"]
                status_text = "采用" if cand["accepted"] else "回滚"
                audition = {}
                if not cand["accepted"]:
                    take = (
                        records
                        / "回滚候选"
                        / f"{tid}-{i + 1:02d}-第{cand['number']}轮.wav"
                    )
                    take.parent.mkdir(exist_ok=True)
                    take.write_bytes(listen_candidate(src, report, i, cand["number"]))
                    audition = dict(
                        file=take.relative_to(dest).as_posix(),
                        file_sha256=checksum(take),
                    )
                val["attempts"].append(
                    dict(
                        n=cand["number"],
                        **audition,
                        decision=status_text,
                        reasons=cand["reasons"],
                        intensity=params["intensity"],
                        parts=len(cand["requests"]),
                        **detail(cand["evidence"]),
                    )
                )
                attempts.append(
                    dict(
                        题号=tid,
                        段号=i + 1,
                        角色=speaker,
                        轮次=cand["number"],
                        核查=names,
                        决策=status_text,
                        依据="。".join(cand["reasons"]),
                        原强度=req["performance"]["intensity"],
                        候选强度=params["intensity"],
                        实际合成输入=" ｜ ".join(x["text"] for x in cand["requests"]),
                        种子="、".join(str(x["seed"]) for x in cand["requests"]),
                        情绪向量=str(emotion_vector(params)),
                        原版转写=a["asr"]["text"],
                        候选转写=cand["evidence"]["asr"]["text"],
                        原音节差异=a["text"]["sound_edits"],
                        候选音节差异=cand["evidence"]["text"]["sound_edits"],
                        候选音频哈希=cand["sha256"],
                    )
                )
            book["rows"].append(val)
            lines.append(
                dict(
                    题号=tid,
                    剧名=title,
                    段号=i + 1,
                    角色=speaker,
                    核查=names,
                    保留=status,
                    采用轮次=row["accepted_round"],
                    正文=req["text"],
                    音色指纹=req["reference_sha256"],
                    原版起秒=val["before"]["start"],
                    原版止秒=val["before"]["end"],
                    保留起秒=val["after"]["start"],
                    保留止秒=val["after"]["end"],
                    原版转写=a["asr"]["text"],
                    保留转写=b["asr"]["text"],
                    原音节差异=a["text"]["sound_edits"],
                    保留音节差异=b["text"]["sound_edits"],
                    原强度=val["before"]["intensity"],
                    保留强度=val["after"]["intensity"],
                    原高位基频=val["before"]["top"],
                    保留高位基频=val["after"]["top"],
                    原短时电平=val["before"]["level"],
                    保留短时电平=val["after"]["level"],
                    提示="。".join(row["attention"]),
                    原始片段哈希=orig["sha256"],
                    保留片段哈希=best["sha256"],
                )
            )
        book["totals"] = totals
        books.append(book)
        overview.append({k: v for k, v in book.items() if k != "rows"})
    need(books, "未发现整剧")
    write_table(lines, records / "逐段复核.csv")
    write_table(attempts, records / "重配及决策.csv")
    save(records / "摘要.json", overview)
    render_report(books, dest, notes)
    print(f"已复核 {len(books)} 篇、{len(lines)} 段、{len(attempts)} 次候选")
    return books


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--notes", type=Path)
    opt = cli.parse_args()
    export(opt.root, opt.dest, read(opt.notes) if opt.notes else None)
