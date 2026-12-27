"""Small, deterministic pieces of the feedback loop. No experiment/judge dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re

from .review_protocol import indexed_segments, validate_refs

_HEADER = re.compile(
    r"^(?:以下|下列|下述|上述)?(?:这)?(?:[0-9一二三四五六七八九十]+[项条点])?(?:均|都)?(?:为|是)?(?:必须满足的|必须遵守的|务必满足的|必须满足|需满足的|须满足的)?(?:验收条件|硬性要求|硬要求|验收要求|要求|约束条件|条件|验收标准|约束)[：:]?$"
)
_TERMINAL = re.compile(
    r"(?:最后一(?:次|声|下)|末次|最后的|终场(?:时)?(?:的)?(?:那一?声|那次)?|末场(?:的)?|收尾时(?:的)?|最终那次)"
    r"(?:出现的|响起的|的)?([^，。！？；、\s]{1,18}?)(?=必须|须|应当|需要|应|要|促使|才|触发|使|导致|响|后|一响|改变|让|时|[，。；！？]|$)"
)
_STATES = {"satisfied": 0, "uncertain": 1, "violated": 2}
_REL = {"supported": "satisfied", "uncertain": "uncertain", "substituted": "violated"}
CRAFT_AXES = {
    "conflict": "plot_structure",
    "agency": "character_consistency",
    "voice": "dialogue_quality",
    "dialogue": "dialogue_quality",
    "pace": "plot_structure",
    "emotion": "character_consistency",
    "payoff": "plot_structure",
    "audibility": "logic_coherence",
}


@dataclass
class ReviewBudget:
    remaining: int = 2
    used: list = field(default_factory=list)

    def take(self, reason):
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        self.used.append(reason)
        return True


_NUMBERING = re.compile(
    r"^(?:[Hh]\s*\d{1,2}\s*[：:.、)）\-]|[①-⑳]|(?:[一二三四五六七八九十]+|\d{1,2})[、)）]|\([0-9]{1,2}\)|（[0-9]{1,2}）)\s*"
)


def without_number(text):
    return _NUMBERING.sub("", text.strip(), count=1).strip()


def is_header(text):
    text = without_number(text)
    if not text or re.fullmatch(r"(?:[Hh]\d+|题名|标题|角色表|任务说明|背景设定|题面|验收栏)[：:]?", text):
        return True
    return bool(_HEADER.fullmatch(re.sub(r"\s+", "", text).strip("；。")))


def clauses(text):
    return [without_number(v) for v in re.split(r"[。！？；\n]", text) if v.strip() and not is_header(v)]


def key(text):
    return re.sub(r"[。！？；，、\s]", "", without_number(text))


def clause_id(text):
    return "q-" + hashlib.sha256(key(text).encode("utf8")).hexdigest()[:16]


def terminal_cue(text):
    m = _TERMINAL.search(text)
    return m.group(1).strip("的 ") if m else ""


def last_mention(story, cue):
    if not cue:
        return None
    rows = [r for r in indexed_segments(story) if cue in r["text"]]
    # Ignore only explicit retrospective references with an earlier occurrence.
    recall = re.compile(r"(?:回想|回忆|提起|复述|重提|回顾|回放|想起|记不记得|还记得|那时候的|刚才的|刚才那)")
    for row in reversed(rows):
        if not recall.search(row["text"].split(cue)[0][-14:]):
            return row
    return rows[-1] if rows else None


def finalize_requirement(row, story):
    """Only tighten an aggregate finding, never erase independent negative evidence."""
    uid = clause_id(row["requirement"])
    row["clause_id"] = uid
    parts = row.get("parts", [])
    if not isinstance(parts, list):
        raise ValueError("parts 必须是逐项证据数组")
    seen = set()
    aggregate = row["status"]
    for p in parts:
        if not isinstance(p, dict) or p.get("status") not in _STATES:
            raise ValueError("子条件状态无效")
        aspect = str(p.get("aspect", "")).strip()
        if not aspect or aspect in seen:
            raise ValueError("每个子条件需独立且不重复的 aspect")
        seen.add(aspect)
        p["part_id"] = uid + "/" + aspect
        p["evidence_refs"] = validate_refs(p.get("evidence_refs"), story)
        if _STATES[p["status"]] > _STATES[aggregate]:
            aggregate = p["status"]
            if p.get("issue_id"):
                row["issue_id"] = p["issue_id"]
            row["evidence_refs"] = unique_refs(row["evidence_refs"], p["evidence_refs"])
    row["status"] = aggregate
    if row.get("causal_test"):
        row["causal_test"]["part_id"] = uid + "/trigger"


def unique_refs(a, b):
    seen = set()
    out = []
    for v in [*a, *b]:
        k = (v["segment_id"], v["quote"])
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def merge_causal_trace(row, trace):
    # The request-level conclusion belongs to the entire conjunction. A favourable
    # trace may establish only the trigger, never time, knowledge or completion.
    prior = row["status"]
    row.setdefault("trace_history", []).append(
        {
            "status": prior,
            "evidence_refs": row["evidence_refs"],
            "reason": row.get("reason", ""),
            "issue_id": row.get("issue_id"),
            "causal_test": row.get("causal_test"),
        }
    )
    row["causal_test"] = {
        k: trace[k]
        for k in ("expected_trigger", "actual_trigger", "effect", "relation", "evidence_refs", "reason")
    }
    status = _REL[trace["relation"]]
    row["status"] = max((prior, status), key=_STATES.get)
    row["evidence_refs"] = unique_refs(row["evidence_refs"], trace["evidence_refs"])
    row["reason"] = (row.get("reason", "") + " 【补核诱因】" + trace["reason"]).strip()


def same_clause(a, b):
    return bool(key(a)) and key(a) == key(b)


def linked_requirement(req, issue_id):
    return bool(issue_id and req.get("issue_id") == issue_id and not is_header(req.get("requirement", "")))


def old_risk(clause, candidate):
    """Exemption from the *new* risk veto requires explicit two-version proof.
    Release still checks the current pending list and all severe issues.
    """
    review = candidate.revision_review
    if not review.get("valid"):
        return False
    reqs = [
        r
        for r in candidate.fact_audit.get("requirements", [])
        if same_clause(clause, r["requirement"]) and r["status"] != "satisfied"
    ]
    if not reqs or any(r["status"] != "violated" or not r.get("issue_id") for r in reqs):
        return False
    verified = {
        c["issue_id"]
        for c in review.get("candidate_issues", [])
        if c.get("origin") == "pre_existing"
        and c.get("same_risk_confirmed", True)
        and c.get("previous_evidence_refs")
        and c.get("candidate_evidence_refs")
        and str(c.get("reason", "")).strip()
    }
    return all(r["issue_id"] in verified for r in reqs)


def changed_ids(previous, candidate):
    def signature(s):
        return {r["segment_id"]: (r["type"], r["speaker"], r["text"]) for r in indexed_segments(s)}

    a, b = signature(previous), signature(candidate)
    changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    # A moved line may change meaning even with identical wording.
    for i, j in zip((x for x in a if x in b), (x for x in b if x in a)):
        if i != j:
            changed.update((i, j))
    return changed


def separate_old_defect(requirement, target, review, prior, candidate, changed):
    """A broad quality check can now refer to a different, demonstrably old defect.

    Issue IDs are local to one version. Only credit a specific, independently
    rechecked repair. Never clear the broad check or a pending hard requirement.
    """
    before, after = prior.fact_audit, candidate.fact_audit
    old_pending = {key(t) for t in before.get("pending_hard_requirements", [])}
    new_pending = {key(t) for t in after.get("pending_hard_requirements", [])}
    broad = key(requirement["requirement"])
    if (not old_pending or "pending_hard_requirements" not in after
            or not broad or broad in old_pending | new_pending
            or requirement.get("status") != "violated" or requirement.get("parts")
            or requirement.get("causal_test") or terminal_cue(requirement["requirement"])):
        return None

    def refs(row):
        return {r["segment_id"] for r in row if isinstance(r, dict) and "segment_id" in r}

    def single(rows, name):
        matches = [x for x in rows if key(x["requirement"]) == name]
        return matches[0] if len(matches) == 1 else None

    previous = before.get("requirements", [])
    current = after.get("requirements", [])
    pending = single(current, broad)
    if (not pending or single(previous, broad) is None
            or pending["status"] != "violated" or pending.get("causal_test")):
        return None
    new_id = pending.get("issue_id")
    # The verifier must link the outstanding diagnosis to another old goal,
    # with unchanged evidence in BOTH versions and no conflicting subfinding.
    parts = pending.get("parts", [])
    if any(p["status"] != "satisfied" and not (
            p["status"] == "violated" and p.get("issue_id") == new_id) for p in parts):
        return None
    links = [v for v in review["targets"] if new_id in (v.get("candidate_issue_ids") or [])]
    if not new_id or len(links) != 1 or links[0]["status"] != "unresolved":
        return None
    previous_id = links[0]["issue_id"]
    fixed = target["issue_id"]
    if previous_id == fixed:
        return None
    origin = next((r for r in review["candidate_issues"] if r["issue_id"] == new_id), None)
    if not origin or origin["origin"] != "pre_existing" or not origin.get("same_risk_confirmed", True):
        return None
    old = {i.issue_id: i for i in prior.actionable_issues()}
    new = {i.issue_id: i for i in candidate.actionable_issues()}
    if previous_id not in old or new_id not in new or fixed not in old:
        return None
    other = (refs(pending["evidence_refs"]) & refs(new[new_id].evidence_refs)
             & refs(old[previous_id].evidence_refs)
             & refs(origin.get("previous_evidence_refs") or [])
             & refs(origin.get("candidate_evidence_refs") or []))
    footprint = (refs(pending["evidence_refs"]) | refs(old[previous_id].evidence_refs)
                 | refs(new[new_id].evidence_refs))
    if not other or footprint & changed or other & refs(old[fixed].evidence_refs):
        return None
    anchors = (changed & refs(target["candidate_evidence_refs"]) & refs(old[fixed].evidence_refs)
               & refs(requirement["evidence_refs"]))
    if not anchors:
        return None
    for name in sorted(old_pending - new_pending):
        a, b = single(previous, name), single(current, name)
        if not a or not b or not linked_requirement(a, fixed):
            continue
        overlap = anchors & refs(a["evidence_refs"]) & refs(b["evidence_refs"])
        if (overlap and a["status"] == "violated" and b["status"] == "satisfied"
                and all(x["status"] == "satisfied" for x in b.get("parts", []))
                and (b.get("causal_test") or {}).get("relation", "supported") == "supported"):
            return dict(repaired_requirement=a["requirement"], pending_requirement=pending["requirement"],
                        old_unresolved_id=previous_id, current_id=new_id,
                        changed_evidence=sorted(overlap), unchanged_evidence=sorted(other))
    return None


def bind_actual_changes(previous_story, story, prior, review):
    """A resolved goal must touch its old evidence, its edit area or a cited new dependency."""
    changed = changed_ids(previous_story, story)
    issues = {v.issue_id: v for v in prior.actionable_issues()}
    for row in review["targets"]:
        if row["status"] != "resolved":
            continue
        old = issues[row["issue_id"]]
        if row["issue_id"] == prior.fact_audit.get("character_check", {}).get("issue_id"):
            continue
        refs = old.evidence_refs + row["candidate_evidence_refs"]
        linked = {r["segment_id"] for r in refs} | set(old.edit.get("target_ids", []))
        row["related_changes"] = sorted(linked & changed)
        if not row["related_changes"]:
            row["status"] = "uncertain"
            row["reason"] += "。没有引用实际发生变化的证据段、编辑位置或远端依赖，未计作修复。"


def creative_hint(raw, story):
    if not isinstance(raw, dict) or raw.get("axis") not in CRAFT_AXES:
        return None
    for k in ("problem", "listener_effect", "action", "acceptance_check", "preserve"):
        if not isinstance(raw.get(k), str) or not raw[k].strip():
            return None
    try:
        refs = validate_refs(raw.get("evidence_refs"), story)
    except (ValueError, TypeError, KeyError):
        return None
    targets = raw.get("target_ids")
    positions = {r["segment_id"]: i for i, r in enumerate(indexed_segments(story), 1)}
    if (
        not isinstance(targets, list)
        or not 1 <= len(targets) <= 3
        or any(not isinstance(t, str) or t not in positions for t in targets)
    ):
        return None
    if len(set(targets)) != len(targets):
        return None
    if not set(targets).intersection(r["segment_id"] for r in refs):
        return None
    return dict(
        axis=raw["axis"],
        problem=raw["problem"],
        listener_effect=raw["listener_effect"],
        evidence_refs=refs,
        action=raw["action"],
        acceptance_check=raw["acceptance_check"],
        preserve=raw["preserve"],
        target_ids=targets,
        positions=[positions[t] for t in targets],
    )


def select_targets(evaluation):
    """Pick a primary problem plus at most one related, non-duplicate problem.
    The verifier still sees *all* previous goals, including the deferred ones.
    """

    def area(i):
        return set((i.edit or {}).get("target_ids", [])) or {r["segment_id"] for r in i.evidence_refs}

    severity = {"critical": 0, "major": 1, "minor": 2}
    measured = {v["issue_id"] for v in evaluation.fact_audit.get("literal_counts", [])}
    items = sorted(
        evaluation.actionable_issues(),
        key=lambda i: (
            severity.get(i.severity, 3),
            i.issue_id not in measured,
            i.dimension not in {"premise_adherence", "logic_coherence"},
            not i.issue_id.startswith("measured-length"),
        ),
    )
    if not items:
        return []
    first = items[0]
    selected = [first]
    for other in items[1:]:
        if (
            other.issue_id != first.issue_id
            and (other.issue_id.startswith("measured-length") or area(other) & area(first))
            and key(other.evidence) != key(first.evidence)
            and (other.dimension != first.dimension or area(other) != area(first))
        ):
            selected.append(other)
            break
    return selected


def repair_plan(evaluation, targets):
    check = evaluation.fact_audit.get("character_check", {})
    tasks = [
        dict(
            issue_id=t.issue_id,
            evidence=t.evidence,
            edit=t.edit,
            action=t.action,
            acceptance=t.acceptance_check,
        )
        for t in targets
    ]
    plan = dict(
        tasks=tasks,
        protect=evaluation.strengths[:3],
        deferred=[i.issue_id for i in evaluation.actionable_issues() if i not in targets],
    )
    for task in tasks:
        task["related_evidence"] = [
            r
            for i in evaluation.actionable_issues()
            if i.issue_id == task["issue_id"] or key(i.evidence) == key(task["evidence"])
            for r in i.evidence_refs
        ]
        task["dependencies"] = [
            r
            for r in evaluation.fact_audit.get("requirements", [])
            if linked_requirement(r, task["issue_id"])
        ]
    if check.get("minimum") is not None:
        plan.update(
            count=check["count"],
            minimum=check["minimum"],
            maximum=check["maximum"],
            net_character_range=[check["minimum"] - check["count"], check["maximum"] - check["count"]],
        )
    return plan
