"""Opt-in local run receipts. Never store HTTP headers, dialogue, prompts or raw responses."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os

_file = None
_mode = None


def fingerprint(value):
    raw = value if isinstance(value, str) else json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def begin(job, mode):
    global _file, _mode
    _file, _mode = None, mode
    target = os.environ.get("ITERDRAMA_RECEIPTS", "")
    if not target:
        return
    try:
        folder = Path(target)
        folder.mkdir(parents=True, exist_ok=True)
        _file = folder / (Path(job).stem + ".jsonl")
        write("job")
    except (OSError, ValueError):
        _file = None


def write(event, **data):
    if not _file:
        return
    entry = dict(at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 mode=_mode, event=event, **data)
    try:
        with _file.open("a", encoding="utf-8") as out:
            out.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def response(role, number, result):
    if not _file:
        return
    summary = dict(role=role, number=number, status=result.status_code)
    try:
        payload = json.loads(result.request.content)
        messages = payload.get("messages", [])
        summary.update(requested_model=payload.get("model"),
                       messages_sha256=fingerprint(messages))
        if len(messages) > 1 and role == "writer":
            try:
                batch = json.loads(messages[1]["content"])
            except (TypeError, ValueError):
                batch = None
            if isinstance(batch, dict) and "global_arc" in batch and "requested" in batch:
                summary.update(
                    requested_indices=[n for n in batch["requested"] if type(n) is int],
                    arc_sha256=fingerprint(batch["global_arc"]) if batch["global_arc"] else None,
                    profiles_sha256=fingerprint(batch.get("characters")),
                    scene_count=len(batch.get("voice_scenes", [])),
                    previous_roles=len(batch.get("previous_states", {})),
                )
        if 200 <= result.status_code < 300:
            result.read()
            body = result.json()
            choice = body["choices"][0]
            content = choice["message"].get("content") or ""
            usage = body.get("usage") or {}
            summary.update(returned_model=body.get("model"), finish=choice.get("finish_reason"),
                           response_id_hash=fingerprint(body["id"]) if body.get("id") else None,
                           content_sha256=fingerprint(content),
                           usage={key: usage[key] for key in ("prompt_tokens", "completion_tokens",
                                  "total_tokens") if type(usage.get(key)) is int})
    except (KeyError, ValueError, IndexError, TypeError, AttributeError):
        summary["receipt_incomplete"] = True
    write("model", **summary)


def speech(receipt, *, replay=False):
    if not _file:
        return
    req = receipt["request"]
    write("speech", model=req.get("model"), rate=req.get("rate"), key=receipt["key"],
          samples=receipt["samples"], wav_hash=receipt["wav_hash"], cached=receipt["cached"],
          elapsed_s=receipt.get("elapsed_s"), reference_sha256=req.get("reference_hash"),
          spoken_sha256=fingerprint(req["text"]), instruction_sha256=fingerprint(req["instruction"]),
          replay_source=replay)

