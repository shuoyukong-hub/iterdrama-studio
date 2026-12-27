"""Read serialized reviews consistently in the desktop and command-line clients."""

from __future__ import annotations

import hashlib
import json
import math


def review_key(project):
    """Settings that affect judgment. Runtime choices and casting do not change it."""
    target = project["target"]
    inputs = {k: project.get(k, "") for k in ("title", "premise", "cast", "genre", "requirements")}
    inputs.update(
        target=target,
        low=project.get("low", round(target * 0.9)),
        high=project.get("high", round(target * 1.1)),
        threshold=float(project["threshold"]),
    )
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def decision_score(evaluation):
    """Use the evidence-adjusted score. Never use a rejected row's retained_score."""
    value = evaluation.get("assessment", {}).get("decision_quality")
    if value is None:
        value = evaluation.get("overall_score")
    if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 5:
        return value
    return None


def _retained_review(project):
    """Find the retained judgment. Bookmarks and declined revisions add no judgment."""
    for item in reversed(project["history"]):
        if not item["accepted"]:
            continue
        if item["story"] != project["story"]:
            return None
        if not item["evaluation"] and item.get("label") == "手动保存":
            continue
        if decision_score(item["evaluation"]) is None:
            return None
        return item
    return None


def current_review(project):
    item = _retained_review(project)
    if item is None:
        return None
    if "review_key" in item:
        if item["review_key"] != review_key(project):
            return None
    elif "设定已变更" in project.get("status", ""):
        return None
    return item


def current_score(project):
    row = current_review(project)
    return decision_score(row["evaluation"]) if row else None


def text_ready(project):
    """Recording progress cannot override textual release gates."""
    row = current_review(project)
    if not row:
        return False
    e = row["evaluation"]
    audit = e.get("fact_audit", {})
    release = audit.get("release_decision", {})
    if (
        audit.get("pending_hard_requirements")
        or (audit.get("closure_check") or {}).get("classification_conflicts")
        or release.get("barriers")
        or release.get("eligible") is False
        or e.get("assessment", {}).get("ready") is False
        or decision_score(e) < project["threshold"]
    ):
        return False
    target = project["target"]
    n = sum(len(s["text"]) for s in project["story"]["segments"])
    if not project.get("low", round(target * 0.9)) <= n <= project.get("high", round(target * 1.1)):
        return False
    return (
        row.get("text_passed", release.get("eligible", e.get("assessment", {}).get("ready", False))) is True
    )


def pin_legacy_review(project):
    """Before changing an old brief, remember which brief its score belongs to."""
    row = _retained_review(project)
    if row is not None and "review_key" not in row:
        # Legacy projects kept invalidation only in status, which rendering replaces.
        # We cannot reconstruct the old brief, so only a fresh review may clear it.
        stale = "设定已变更" in project.get("status", "")
        row["review_key"] = "legacy-stale" if stale else review_key(project)
