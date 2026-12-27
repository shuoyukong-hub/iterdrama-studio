"""Independent experiment-only reader. Do not import this module from the application."""

from __future__ import annotations

import hashlib
import json

from audio_drama import rubric
from audio_drama.evaluator import evaluate_story
from audio_drama.review_protocol import indexed_segments


def blind_input(story, *, premise, character_specs="", hard_requirements=""):
    """Whitelist public data, including for saved project snapshots. Never send a group, path or history."""
    doc = story.as_dict() if hasattr(story, "as_dict") else story
    rows = indexed_segments(doc)
    return {
        "premise": premise,
        "character_specs": character_specs,
        "hard_requirements": hard_requirements,
        "story": {
            "title": "",
            "characters": [{"name": c["name"]} for c in doc.get("characters", [])],
            "segments": [
                {"segment_id": f"s{i:04d}", "type": r["type"], "speaker": r["speaker"], "text": r["text"]}
                for i, r in enumerate(rows, 1)
            ],
        },
    }


def read_once(
    story,
    *,
    premise,
    character_specs="",
    hard_requirements="",
    client,
    model,
    threshold=rubric.DEFAULT_THRESHOLD,
):
    """One fresh assessment per call. No product credentials or internal decisions are used."""
    if client is None or not isinstance(model, str) or not model.strip():
        raise ValueError("请明确提供独立评审客户端和模型")
    public = blind_input(
        story, premise=premise, character_specs=character_specs, hard_requirements=hard_requirements
    )
    payload = json.dumps(public, sort_keys=True, ensure_ascii=False)
    result = evaluate_story(
        **public,
        client=client,
        model=model,
        pass_threshold=threshold,
        metric_profile=rubric.PROFILE,
        prepare_editor=False,
    )
    return dict(
        input_hash=hashlib.sha256(payload.encode()).hexdigest(), requested_model=model, **result.as_dict()
    )


def read_pair(story, **options):
    """Two independent single reads. Preserve disagreements instead of cherry-picking a winner."""
    a, b = (read_once(story, **options) for _ in range(2))
    if a["input_hash"] != b["input_hash"]:
        raise ValueError("两次输入不一致")
    dimensions = {k: (a["dimensions"][k]["score"] + b["dimensions"][k]["score"]) / 2 for k in rubric.LABELS}

    def facts(r):
        return sorted(
            (x["requirement"], x["status"], (x.get("causal_test") or {}).get("relation", ""))
            for x in r["fact_audit"]["requirements"]
        )

    disputed = facts(a) != facts(b) or any(
        a["assessment"][k] != b["assessment"][k] for k in ("facts_passed", "ready")
    )
    return {
        "metric_profile": rubric.PROFILE,
        "input_hash": a["input_hash"],
        "mean_dimensions": dimensions,
        "mean_quality": sum(dimensions.values()) / len(dimensions),
        "disputed": disputed,
        "ready": None if disputed else a["assessment"]["ready"],
        "reads": [a, b],
    }
