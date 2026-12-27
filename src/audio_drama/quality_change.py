"""Signed, evidence-backed changes. Neither a verifier nor a veto can rewrite a raw grade."""

from __future__ import annotations

import re
from statistics import median

from . import rubric
from .active_revision import impact_anchors
from .review_protocol import indexed_segments, validate_refs
from .revision_policy import changed_ids, same_clause

IMPACTS = """
独立核查 impact_axes 指定的每个维度。它没有给出变化方向，不可推断新稿较好。
dimension_impacts 数组逐项且仅覆盖这些维度。每项含 dimension（英文键）、direction
（gain/loss/stable/uncertain）、previous_refs、candidate_refs、reason。前后引用均非空，
每条含 segment_id、逐字 quote。引用改动本身，reason 解释听众实际得到或损失了什么，能否跨档。
无跨档影响用 stable，无法确认用 uncertain。gain 或 loss 另给 effect_ref，含 side
（candidate 或 previous）、segment_id、quote，指向最能体现该效果的具体一句。删去的效果可引旧稿。
effect_ref 也应列入对应版本的引用。若多项共用一个改动，必须分别举出有变化的独立后果，
或说明原句未变但前文改变了它的含义（另填 context_reason，并引用该句在两版的原文和发生改变的依据）。
同一改变可能改变不同的后续行为，逐维引用各自不同的后果。仅是同一个效果的不同说法时，
只给最直接的一项，其他用 stable。优先列最直接的影响。没有指定维度时返回空数组。
逐维对照相邻档的必要条件。前后都满足同一档时，即使某句更顺也应填 stable。
原先已存在的优点、删掉同义词、某处修复顺带产生的整体好感，均不足以单独跨档。
"""


def axes_to_check(previous, candidate):
    a, b = map(rubric.decision_scores, (previous, candidate))
    return [k for k in rubric.LABELS if a[k] != b[k]]


def validate_impacts(rows, axes, before, after):
    if (
        not isinstance(rows, list)
        or len(rows) != len(axes)
        or {r.get("dimension") for r in rows} != set(axes)
    ):
        raise ValueError("dimension_impacts 必须逐一覆盖 impact_axes，不预设方向")
    clean = []
    for r in rows:
        direction = r.get("direction")
        if direction not in {"gain", "loss", "stable", "uncertain"}:
            raise ValueError("无效的跨档方向")
        if not isinstance(r.get("reason"), str) or not r["reason"].strip():
            raise ValueError("缺少具体听觉影响")
        item = {
            "dimension": r["dimension"],
            "direction": direction,
            "reason": r["reason"].strip(),
            "previous_refs": validate_refs(r.get("previous_refs"), before),
            "candidate_refs": validate_refs(r.get("candidate_refs"), after),
        }
        if direction in {"gain", "loss"}:
            ref = r.get("effect_ref")
            if not isinstance(ref, dict) or ref.get("side") not in {"previous", "candidate"}:
                raise ValueError("跨档须用 effect_ref 标出效果所在原句和 side")
            cited = before if ref["side"] == "previous" else after
            item["effect_ref"] = dict(validate_refs([ref], cited)[0], side=ref["side"])
            if isinstance(r.get("context_reason"), str):
                item["context_reason"] = r["context_reason"].strip()
        clean.append(item)
    return clean


def _key(text):
    return re.sub(r"[\W_]", "", text).casefold()


def assess(before, after, previous, candidate, impacts, *, confirmed=()):
    """Match each change to a distinct outcome. One shared cause may have several consequences."""
    a, b = map(rubric.decision_scores, (previous, candidate))
    changes = changed_ids(before, after)
    by_axis = {
        k: {
            "dimension": k,
            "raw": candidate.dimensions[k].score - previous.dimensions[k].score,
            "decision_delta": b[k] - a[k],
            "verified": 0,
            "status": "unchanged" if a[k] == b[k] else "pending",
        }
        for k in a
    }
    seen = []
    # An overlapping gain cannot claim evidence before a cost, especially a listening loss.
    ordered = sorted(impacts, key=lambda i: (i["direction"] != "loss", i["dimension"] != "audibility"))
    for item in ordered:
        axis = item["dimension"]
        entry = by_axis[axis]
        diff = entry["decision_delta"]
        if not diff:
            continue
        direction = item["direction"]
        anchors = set(impact_anchors(before, after, item["previous_refs"], item["candidate_refs"])) & changes
        entry.update(reason=item["reason"], changed_ids=sorted(anchors))
        if direction == "stable":
            entry.update(status="drift")
            continue
        if not anchors or direction != ("gain" if diff > 0 else "loss"):
            entry.update(problem="引文未命中实际改动或方向有分歧")
            continue
        if abs(diff) >= 2 and axis not in confirmed:
            entry.update(problem="跨越至少两档，需补审")
            continue
        effect = item["effect_ref"]
        outcome = _key(effect["quote"])
        reason = _key(item["reason"])
        if not outcome or not reason:
            entry.update(problem="没有可辨认的作用证据")
            continue
        # Distinct outcomes may share an initiating line. Requoting that line,
        # even on the opposite side of the edit, cannot fund another point.
        # Even if the cause really changed, an unrelated unchanged sentence cannot be used
        # as a new witness. Previously unchanged outcomes need an explicit dependency.
        witness = {"segment_id": effect["segment_id"], "quote": effect["quote"]}
        witness_anchors = impact_anchors(
            before,
            after,
            [witness] if effect["side"] == "previous" else [],
            [witness] if effect["side"] == "candidate" else [],
        )
        contextual = item.get("context_reason") and all(
            any(effect["quote"] in r["quote"] for r in item[k]) for k in ("previous_refs", "candidate_refs")
        )
        if not witness_anchors and not contextual:
            entry.update(problem="效果原句本身未变，缺少前后语境变化证据")
            continue
        duplicate = next(
            (
                v
                for v in seen
                if (
                    v["effect"] == effect["segment_id"]
                    or v["reason"] == reason
                    or v["quote"] == outcome
                    or (
                        anchors & v["anchors"]
                        and effect["segment_id"] in anchors & v["anchors"]
                        and v["effect"] in anchors & v["anchors"]
                    )
                )
            ),
            None,
        )
        if duplicate:
            if duplicate["sign"] != (diff > 0):
                entry.update(problem="相反方向复用同一后果")
            else:
                entry.update(status="duplicate", duplicate_of=duplicate["axis"])
            continue
        seen.append(
            {
                "axis": axis,
                "sign": diff > 0,
                "effect": effect["segment_id"],
                "quote": outcome,
                "reason": reason,
                "anchors": anchors,
            }
        )
        entry.update(status="verified", verified=diff, effect_ref=effect)
    total = sum(r["verified"] for r in by_axis.values())
    pending = [k for k, r in by_axis.items() if r["status"] == "pending"]
    low = total + sum(min(0, by_axis[k]["decision_delta"]) for k in pending)
    high = total + sum(max(0, by_axis[k]["decision_delta"]) for k in pending)
    return {
        "dimensions": by_axis,
        "pending": pending,
        "verified_delta": total / 8,
        "lower": low / 8,
        "upper": high / 8,
        "raw_delta": candidate.overall_score - previous.overall_score,
    }


def calibrate(previous, candidate, change):
    """Only evidenced changes move the running grade. Cold scores stay available for audit."""
    base = rubric.decision_scores(previous)
    calibrated = {}
    for axis, old in base.items():
        row = change["dimensions"][axis]
        # 'verified' is signed and already accounts for disputed votes and shared effects.
        if row["verified"] and row["status"] != "verified":
            raise ValueError("未核实的档差不能进入判定分")
        calibrated[axis] = old + row["verified"]
        if calibrated[axis] not in range(1, 6):
            raise ValueError("核验档位越界")
        row.update(baseline=old, calibrated=calibrated[axis])
    # Keep a veto on gate losses seen by a fresh read even if relative evidence is missing.
    read = rubric.read_scores(candidate)
    if not rubric.quality_barriers(calibrated, candidate.pass_threshold):
        losses = rubric.quality_barriers(read, candidate.pass_threshold)
        if losses:
            change["gate_disagreement"] = losses
    candidate.fact_audit["verified_scores"] = calibrated
    change["calibrated_delta"] = (sum(calibrated.values()) - sum(base.values())) / len(base)


def measure(
    before, after, previous, candidate, review, ask, budget, premise, character_specs, *, followup_budget=None
):
    """One bounded adjudication per candidate, isolated from factual and tie-break budgets."""
    candidate.fact_audit.pop("verified_scores", None)
    impacts = review["dimension_impacts"]
    result = assess(before, after, previous, candidate, impacts)
    rows = result["dimensions"]
    scores = rubric.decision_scores(candidate)
    # For a disputed gate, compare the candidate to the same scores without unsupported changes.
    other = {
        k: v - rows[k]["decision_delta"] if rows[k]["status"] in {"pending", "drift", "duplicate"} else v
        for k, v in scores.items()
    }
    # Opposing disputed changes can cancel out. Compare both extremes, not just the sum.
    low = {k: min(scores[k], other[k]) for k in scores}
    high = {k: max(scores[k], other[k]) for k in scores}
    gate = bool(rubric.quality_barriers(low, candidate.pass_threshold)) != bool(
        rubric.quality_barriers(high, candidate.pass_threshold)
    )
    contested = [
        k
        for k, r in rows.items()
        if abs(r["decision_delta"]) >= 2
        or (
            r["status"] in {"drift", "pending", "duplicate"}
            and (gate or (k == "audibility" and r["decision_delta"] < 0))
        )
    ]
    if contested and (review.get("introduced_severe_ids") or review.get("severity_escalations")):
        result["deferred"] = contested  # A fresh read cannot reverse a hard veto.
    elif contested:
        if budget is not None and budget.remaining >= 2:
            visible, validate = rubric.quality_request(after, premise, character_specs, axes=contested)
            votes = []
            for _ in range(2):
                budget.take("quality_adjudication")
                votes.append(ask(rubric.quality_prompt(contested), visible, validate)["dimensions"])
            final = {k: median([scores[k], *(v[k]["score"] for v in votes)]) for k in contested}
            candidate.fact_audit["adjudicated_scores"] = final
            review["adjudication"] = {"axes": contested, "reads": votes, "median": final}
            result = assess(before, after, previous, candidate, impacts, confirmed=contested)
        else:
            result["deferred"] = contested
    # Resolve only material uncertainty and only once. A focused read sees neither votes nor grades.
    disputed = result["pending"]
    if (
        disputed
        and not result.get("deferred")
        and not (review.get("introduced_severe_ids") or review.get("severity_escalations"))
        and risk_or_doubt(result, factual=bool(rubric.fact_barriers(previous)))[0] == "hold"
        and followup_budget is not None
        and followup_budget.take("quality_evidence")
    ):
        payload = {
            "premise": premise,
            "requested_characters": character_specs,
            "impact_axes": disputed,
            "previous": indexed_segments(before),
            "candidate": indexed_segments(after),
        }
        prompt = (
            "只核对所列维度前后有无独立跨档影响。只输出含 dimension_impacts 的 JSON 对象。"
            + IMPACTS
            + rubric.standards(disputed)
        )
        extra = ask(
            prompt, payload, lambda d: validate_impacts(d.get("dimension_impacts"), disputed, before, after)
        )
        review["impact_followup"] = extra
        merged = [v for v in impacts if v["dimension"] not in disputed] + extra
        result = assess(
            before,
            after,
            previous,
            candidate,
            merged,
            confirmed=review.get("adjudication", {}).get("axes", []),
        )
    calibrate(previous, candidate, result)
    review["quality_change"] = result
    review["credited_impacts"] = [r for r in result["dimensions"].values() if r["verified"] > 0]
    return result


def risk_or_doubt(change, *, factual=False):
    """Return a hold (insufficient evidence) or a veto (confirmed loss), never a bonus."""
    rows = change["dimensions"]
    if rows["audibility"]["verified"] < 0:
        return "rollback", "已核实纯听可懂性下降"
    if any(r["verified"] <= -2 for r in rows.values()) or change["upper"] <= -0.25:
        return "rollback", "已核实单项或合计下降至少两档"
    threshold = -0.125 if factual else 0
    if (
        change.get("deferred")
        or change.get("gate_disagreement")
        or "audibility" in change["pending"]
        or any(abs(rows[k]["decision_delta"]) >= 2 for k in change["pending"])
        or change["lower"] < threshold <= change["upper"]
        or (not factual and change["lower"] <= 0 < change["upper"])
    ):
        return "hold", "跨档争议可能改变去留，保留上版待核"
    if change["verified_delta"] < threshold:
        return "rollback", "已证净变化不足，保留上版"
    return "", ""


def paired_choice(before, after, review, premise, characters, budget, client, model):
    from .editorial_choice import PROMPT, comparison_request
    from .evaluator import _json_review
    from .model_router import get_client, get_model

    if budget is None or budget.remaining < 2:
        return "hold", "同档改动需双向盲读，次数不足，保留上版"
    reads = review["comparisons"] = []
    for reverse in (False, True):
        payload, validate = comparison_request(before, after, premise, characters, reverse=reverse)
        budget.take("reversed_choice")
        reads.append(
            _json_review(
                PROMPT,
                payload,
                validate,
                client=client if client is not None else get_client("evaluator"),
                model=model or get_model("evaluator"),
                max_retries=1,
            )
        )
    if all(r["outcome"] == "candidate" for r in reads):
        return "accept", "主目标有实质改善，同档换序盲读两次均选候选"
    if any(r["outcome"] == "uncertain" for r in reads):
        return "hold", "换序盲读证据不足，保留上版待核"
    return "rollback", "换序盲读未能两次确认候选更优"


def decide_revision(
    before, after, previous, candidate, objections, *, premise, characters, budget, client, model
):
    """Apply safety, verified repair, then editorial preferences in this order."""
    review = candidate.revision_review
    if candidate.fact_audit.get("reused_read"):
        return "rollback", "稿件与之前版本相同，沿用原评，不重复确认进展"
    if not review.get("valid") or "quality_change" not in review:
        return "technical", "修订核验未完成，保留上版"
    if review.get("introduced_severe_ids") or review.get("severity_escalations"):
        return "rollback", "；".join(objections) or "新增或加重了严重问题"
    if review.get("uncertain_ids") or any("待核" in text or "未获确认" in text for text in objections):
        return "hold", "；".join(objections) or "事实核验存在分歧，保留上版待核"
    if objections:
        return "rollback", "；".join(objections)
    if candidate.fact_audit.get("structure_barriers"):
        return "rollback", "可朗读结构存在错误，不能替换原稿"
    for row in candidate.fact_audit.get("requirements", []):
        if row.get("status") != "uncertain" and (row.get("causal_test") or {}).get("relation") != "uncertain":
            continue
        # Even a previously unpublishable draft can have other valid clauses to protect.
        prior = [
            q
            for q in previous.fact_audit.get("requirements", [])
            if same_clause(q["requirement"], row["requirement"])
        ]
        if not prior or any(q.get("status") == "satisfied" for q in prior):
            return "hold", "原有要求出现新的待核证据，保留上版"
    old, new = map(rubric.summary, (previous, candidate))
    change = review["quality_change"]
    facts = not old["facts_passed"]
    outcome, reason = risk_or_doubt(change, factual=facts)
    if outcome:
        return outcome, reason
    if (old["ready"] and not new["ready"]) or (old["facts_passed"] and not new["facts_passed"]):
        return "rollback", "不能失去已有的交付资格或事实验收"
    old_scores, new_scores = map(rubric.decision_scores, (previous, candidate))
    if old_scores["audibility"] >= 4 > new_scores["audibility"]:
        return "rollback", "纯听可懂性跌破 4 分"
    if (not facts and review.get("editorial_review", {}).get("task_status")
            in {"missed", "partial", "uncertain"}):
        status = review["editorial_review"]["task_status"]
        return ("hold" if status == "uncertain" else "rollback"), "本轮场景目标未获完整证实，保留上版"
    if not review["accepted"]:
        state = "hold" if review.get("editorial_review", {}).get("outcome") == "uncertain" else "rollback"
        return state, review["decision"]
    if facts:
        from .information_flow import knowledge_gaps, knowledge_questions
        blockers = rubric.blocking_issue_ids(previous)
        questions = knowledge_questions(previous)
        if questions:
            checked = {r["question_id"] for r in review.get("knowledge_repairs", []) if r["verified"]}
            deferred = set(review.get("deferred_knowledge_ids", []))
            if checked | deferred != set(questions):
                return "hold", "未逐项核实原有知情来源疑点"
            if review.get("verified_question") in checked:
                return "accept", "已核实选定知情疑点的修复" + ("，仅作中间稿" if not new["ready"] else "")
            if new["facts_passed"] and set(old["fact_barriers"]) == set(knowledge_gaps(previous)):
                return "accept", "原有知情疑点已逐项核验，事实验收通过" + ("，仅作中间稿" if not new["ready"] else "")
        if not blockers.intersection(review["resolved_ids"]):
            return "rollback", "原稿未过事实验收，未证实修复原有阻断项"
        return "accept", "已证实修复原有阻断项，未发生硬性退步" + ("，仅作中间稿" if not new["ready"] else "")
    if change["verified_delta"] >= 0.125:
        return "accept", f"目标已核实，已证净变化 {change['verified_delta']:+.3f}。{review['decision']}"
    return paired_choice(before, after, review, premise, characters, budget, client, model)
