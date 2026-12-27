"""Evidence-only follow-ups shared by online and local evaluators."""

from __future__ import annotations

from .review_protocol import indexed_segments, validate_refs
from .revision_policy import (
    changed_ids,
    linked_requirement,
    same_clause,
    terminal_cue,
    last_mention,
    finalize_requirement,
)


def check_omissions(previous, candidate, story, ask, budget):
    """Only supplement a genuinely missing assertion, never overwrite an explicit finding."""
    from .evaluator import pending_requirements

    rows = candidate.fact_audit.get("requirements", [])
    issues = {i.issue_id for i in previous.actionable_issues()}
    old = [
        q
        for q in previous.fact_audit.get("requirements", [])
        if q.get("issue_id") in issues and linked_requirement(q, q.get("issue_id"))
    ]
    missing = list(
        dict.fromkeys(
            q["requirement"]
            for q in old
            if pending_requirements([q["requirement"]], rows)
            and not any(same_clause(q["requirement"], z["requirement"]) for z in rows)
        )
    )
    if not missing or budget is None or not budget.take("missing_requirements"):
        return

    def validate(obj):
        out = {}
        for r in obj.get("checks", []):
            text = r.get("requirement")
            if (
                text not in missing
                or text in out
                or r.get("status") not in {"satisfied", "uncertain", "violated"}
            ):
                raise ValueError("补核须唯一覆盖原条目")
            if not str(r.get("reason") or "").strip():
                raise ValueError("补核没有给出原因")
            refs = validate_refs(r.get("evidence_refs"), story)
            cue = terminal_cue(text)
            last = last_mention(story, cue)
            if (
                cue
                and r["status"] == "satisfied"
                and (last is None or last["segment_id"] not in {x["segment_id"] for x in refs})
            ):
                raise ValueError("末次事件缺少正文证据")
            out[text] = dict(
                requirement=text,
                status=r["status"],
                reason=r["reason"],
                evidence_refs=refs,
                source="focused_omission",
            )
        if set(out) != set(missing):
            raise ValueError("补核遗漏条目")
        return list(out.values())

    checks = ask(
        "仅对候选稿中未逐条记录的要求复核。不得推定未呈现的核心动作。"
        "返回JSON对象，checks数组逐条含requirement原样、status为satisfied、violated或uncertain、"
        "reason、evidence_refs（segment_id与逐字quote）。",
        dict(requirements=missing, segments=indexed_segments(story)),
        validate,
    )
    candidate.fact_audit["omission_checks"] = checks
    for r in checks:
        if r["status"] == "satisfied":
            finalize_requirement(r, story)
            rows.append(r)
    existing = candidate.fact_audit.get("pending_hard_requirements", [])
    if existing:
        candidate.fact_audit["pending_hard_requirements"] = pending_requirements(existing, rows)


def check_origin_disputes(previous_story, story, previous, candidate, review, ask, budget):
    """Previously clear but now disputed. Even unchanged local text can have new dependencies."""
    before = previous.fact_audit.get("requirements", [])
    after = candidate.fact_audit.get("requirements", [])
    by_id = {r["issue_id"]: r for r in review.get("candidate_issues", []) if r["origin"] == "pre_existing"}
    pool = {}
    for row in after:
        uid = row.get("issue_id")
        if (
            uid in by_id
            and row["status"] == "violated"
            and any(
                q["status"] == "satisfied" and same_clause(row["requirement"], q["requirement"])
                for q in before
            )
        ):
            pool.setdefault(uid, []).append(row["requirement"])
    if not pool:
        return
    for uid in pool:
        by_id[uid]["same_risk_confirmed"] = False
    if budget is None or not budget.take("origin_conflict"):
        review["origin_unchecked"] = list(pool)
        return

    def validate(data):
        out = {}
        identifiers = "、".join(sorted(pool))
        for r in data.get("checks", []):
            uid = r.get("issue_id") if isinstance(r, dict) else None
            if not isinstance(uid, str) or uid not in pool or uid in out:
                raise ValueError("冲突复核的 issue_id 须逐字照抄，每个只用一次。允许的完整编号为 " + identifiers)
            if r.get("origin") not in {"pre_existing", "introduced", "uncertain"}:
                raise ValueError("缺陷来源仅可填写 pre_existing、introduced 或 uncertain")
            if not str(r.get("reason") or "").strip():
                raise ValueError("缺少依赖变化说明")
            r["previous_refs"] = validate_refs(r.get("previous_refs"), previous_story)
            r["candidate_refs"] = validate_refs(r.get("candidate_refs"), story)
            out[uid] = r
        if set(out) != set(pool):
            raise ValueError("未完整复核来源冲突，还缺编号 " + "、".join(sorted(set(pool)-set(out))))
        return out

    verdicts = ask(
        "独立比对两版全文中指定条款的缺陷来源，特别检查远端泄密、说话人、时序、触发条件、物件转手和承诺兑现。"
        "仅当两版都存在同一实际缺陷、性质和严重度未恶化时给pre_existing。把模糊处改成明确矛盾视为introduced。"
        "只有措辞或引文相同不足以证明相同风险。无法判断选uncertain。"
        "required_issue_ids 为全部合法编号。每个编号逐字照抄一次，禁止改名、添加后缀或重编序号。"
        "以 issues 的对应证据及诊断确定问题，不得用同一条款的另一项问题代替。"
        "输出JSON对象，checks数组每行含issue_id、origin、reason、previous_refs和candidate_refs（segment_id与逐字quote）。",
        dict(
            requirements=pool,
            required_issue_ids=list(pool),
            issues=[dict(issue_id=row.issue_id, evidence=row.evidence, evidence_refs=row.evidence_refs)
                    for row in candidate.actionable_issues() if row.issue_id in pool],
            previous=indexed_segments(previous_story),
            candidate=indexed_segments(story),
            changed_ids=sorted(changed_ids(previous_story, story)),
        ),
        validate,
    )
    review["origin_recheck"] = verdicts
    for uid, v in verdicts.items():
        by_id[uid]["same_risk_confirmed"] = v["origin"] == "pre_existing"


def check_credit(previous_story, story, previous, evaluation, ask, budget):
    """Restore at most a previously assessed gain. No new score, no evidence borrowing."""
    from .evaluator import apply_evidence_caps

    audit = evaluation.fact_audit
    review = evaluation.revision_review
    if (
        not review.get("accepted")
        or evaluation.actionable_issues()
        or audit.get("pending_hard_requirements")
        or audit.get("pending_knowledge")
        or not audit.get("character_check", {}).get("in_range", True)
        or any(
            r.get("status") == "violated" or (r.get("causal_test") or {}).get("relation") == "uncertain"
            for r in audit.get("requirements", [])
        )
    ):
        return
    low = {k for k, v in evaluation.dimensions.items() if v.score < 4}
    if not low and evaluation.passed:
        return
    caps = {
        c["dimension"]: c
        for c in evaluation.score_adjustments
        if "改动影响证据" in c["reason"] and c["raw_score"] >= 4
    }
    if not caps or not low.issubset(caps) or budget is None:
        return
    limit = low or set(caps)
    allowed = {k: c for k, c in caps.items() if k in limit}
    if not budget.take("score_evidence"):
        return
    changed = changed_ids(previous_story, story)

    def validate(data):
        out = []
        seen = set()
        for row in data.get("impacts", []):
            dim = row.get("dimension")
            if dim not in allowed or dim in seen or not str(row.get("reason") or "").strip():
                raise ValueError("不得复核范围之外的维度或缺少说明")
            seen.add(dim)
            old = validate_refs(row.get("previous_refs"), previous_story)
            new = validate_refs(row.get("candidate_refs"), story)
            if any(v["segment_id"] in changed for v in old + new):
                out.append(dict(dimension=dim, reason=row["reason"], previous_refs=old, candidate_refs=new))
        return out

    evidence = ask(
        "只核验指定维度是否有独立、实质改善。不得猜分，不得用同一处局部改动笼统支持多个维度。"
        "给出JSON对象，impacts数组每行含dimension、reason（原缺陷、具体改变、独立效果）、"
        "previous_refs与candidate_refs（segment_id和逐字quote），至少一端为改变段。证据不足返回空数组。",
        dict(
            dimensions={k: previous.dimensions[k].comment for k in allowed},
            previous=indexed_segments(previous_story),
            candidate=indexed_segments(story),
            changed_ids=sorted(changed),
        ),
        validate,
    )
    review["focused_credit"] = evidence
    from .active_revision import assign_impact
    credits = review.setdefault("credited_impacts", [])
    for row in evidence:
        dim = row["dimension"]
        delta = allowed[dim]
        old = evaluation.dimensions[dim].score
        if delta["raw_score"] > old and assign_impact(previous_story, story, row, changed, credits, focused=True):
            evaluation.dimensions[dim].score = delta["raw_score"]
            evaluation.score_adjustments.append(
                dict(
                    dimension=dim,
                    raw_score=old,
                    score=delta["raw_score"],
                    reason="定向核验确认改动影响，恢复原评分",
                    evidence=row,
                )
            )
    apply_evidence_caps(evaluation)
