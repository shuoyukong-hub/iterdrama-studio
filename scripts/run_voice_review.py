"""Rerender locked S30 T1/A2 inputs outside the experiment. Windows desktop runtime."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "desktop")]

import soundfile as sf
import voice_quality as quality
from assets.index_backend import emotion_vector
from local_speech import LocalRequests, validate_review
from services import engine_story
from studio_data import digest, read, save

from emotion_arc.performance_plan import validate_plan


def log(msg):
    print(datetime.now().strftime("%H:%M:%S"), msg, flush=True)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def inside(base, item):
    p = (base / item).resolve()
    need(base in p.parents, "无效相对路径")
    return p


def load_jobs(source, root, cfg, check_weights=True):
    validate_review(cfg)
    need(
        source != root and source not in root.parents and root not in source.parents,
        "请将结果保存在原实验以外的独立目录",
    )
    lock = read(source / "lock.json")
    lock_hash = file_hash(source / "lock.json")
    need(read(source / "mixes.json")["lock"] == lock_hash, "原实验锁不一致")
    need(lock["study"] == "S30-INDEX1", "仅支持已冻结的 S30 IndexTTS2 实验")
    for relative, checksum in lock["files"].items():
        need(
            file_hash(inside(source, relative)) == checksum, "输入校验失败 " + relative
        )
    weights = Path(cfg["tts_model_dir"]).resolve().parent
    if check_weights:
        log("正在校验 IndexTTS2 权重与推理代码")
        for relative, checksum in read(source / "weights.json").items():
            need(
                file_hash(inside(weights, relative)) == checksum,
                "模型文件已变化 " + relative,
            )
    marker = root / "run.json"
    provenance = dict(
        study="T1-A2-voice-review",
        lock=lock_hash,
        originals="read-only",
        weights=file_hash(source / "weights.json"),
        rounds=cfg["quality_rounds"],
    )
    if root.exists() and any(root.iterdir()):
        need(
            marker.is_file() and read(marker) == provenance,
            "请用空目录或同一任务的续跑目录",
        )
    root.mkdir(parents=True, exist_ok=True)
    save(marker, provenance)
    bank = root / "references"
    bank.mkdir(exist_ok=True)
    refs, codes, entries = {}, {}, []
    for topic, meta in lock["jobs"].items():
        need(re.fullmatch(r"S[0-9]{2}", topic), "无效题号")
        folder = source / "audio" / topic
        t1 = read(folder / "source.json")
        plan = read(folder / "A2/plan.json")
        reqs = read(folder / "A2/requests.json")
        voices = read(folder / "casting.json")["voices"]
        need(
            t1["condition"] == "T1"
            and t1["hash"] == meta["story_hash"]
            and file_hash(folder / "source.json") == meta["source_sha"],
            "T1 正文不一致",
        )
        need(len(reqs) == len(plan) == meta["segments"], "片段数量不符")
        for row, req in zip(plan, reqs):
            code = row["voice"]
            need(
                re.fullmatch("[A-Z][0-9]{2}", code)
                and voices[row["speaker"]] == req["voice"] == code,
                "角色音色不符",
            )
            path = source / "references" / (code + ".wav")
            key = file_hash(path)
            need(key == req["reference_sha256"], "参考录音变化")
            if code not in codes:
                dest = bank / (key[:32] + ".wav")
                if not dest.exists():
                    shutil.copyfile(path, dest)
                need(file_hash(dest) == key, "本地语音库副本不一致")
                codes[code] = key[:32]
                refs[key[:32]] = dict(
                    name=code, transcript="", seconds=sf.info(dest).duration
                )
            need(
                req["engine"] == "index_tts2"
                and req["model"] == provenance["weights"]
                and req["text"] == row["text"]
                and req["emo_vector"] == emotion_vector(row)
                and req["performance"] == {k: row[k] for k in ("emotion", "intensity")}
                and req["emo_alpha"] == 1.0
                and req["use_random"] is False,
                "A2 请求不一致",
            )
        p = dict(
            story=t1["story"],
            title=t1["story"]["title"],
            target=t1["story"]["word_count"],
            voices=voices,
            local_voices={k: codes[v] for k, v in voices.items()},
            plan=plan,
            audio={},
        )
        validate_plan(engine_story(p), voices, plan)
        entries.append((p, root / topic, reqs))
    save(bank / "voices.json", refs)
    jobs = []
    for p, folder, original in entries:
        folder.mkdir(exist_ok=True)
        local = LocalRequests(cfg, root, p["local_voices"])
        requests = [
            local.make(dict(row, seed=req["seed"]))
            for row, req in zip(p["plan"], original)
        ]
        metrics = dict(
            story=lock["jobs"][folder.name]["story_hash"],
            plan=digest(p["plan"]),
            requests=digest(requests),
            model=local.model,
            segments=len(requests),
        )
        inputs = folder / "verified.json"
        need(
            not inputs.exists() or read(inputs) == metrics,
            "已续跑目录中的模型或计划有变化",
        )
        save(inputs, metrics)
        jobs.append((p, folder, local, requests))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "root",
        "tts-python",
        "tts-model-dir",
        "asr-python",
        "asr-model-dir",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    a = parser.parse_args()
    cfg = {
        k: str(v.resolve())
        for k, v in vars(a).items()
        if k.startswith(("tts_", "asr_"))
    }
    cfg.update(tts_engine="index_tts2", quality_enabled=True, quality_rounds=2)
    jobs = load_jobs(a.source.resolve(), a.root.resolve(), cfg)
    render_list = [(folder, req) for _, folder, _, reqs in jobs for req in reqs]
    log(f"输入核验通过，共 {len(jobs)} 篇、{len(render_list)} 段。准备独立基线")
    quality.synthesize(jobs[0][2], render_list, log)
    log("基线片段全部完成")
    if not a.baseline_only:
        quality.run_batch(jobs, log, strict=True)
        for p, folder, _, _ in jobs:
            save(folder / "result.json", dict(title=p["title"], audio=p["audio"]))
            log(f"{folder.name} {p['title']} 质检完成")
    log("本轮完成")


if __name__ == "__main__":
    main()
