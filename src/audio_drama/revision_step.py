"""Prepare one bounded edit. Keep decisions, publication eligibility and working copies distinct."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json

from .evaluator import EvaluationIssue
from .revision_policy import changed_ids, CRAFT_AXES, select_targets, repair_plan, old_risk, key, same_clause


@dataclass
class EditStep:
    kind: str
    source: object
    verify_against: object
    targets: list
    brief: dict

    def message(self):
        text = (
            "本轮仅执行 tasks 中相互关联的修订。不得把评审意见、编号或验收用语念成台词。"
            "先确认人物在哪一段获得信息，哪一动作已经实际完成，哪些后文因此受影响。"
            "保留先前成立的证词、动作顺序、时刻、物件去向和角色选择。正文字符包括标点。"
        )
        if self.brief.get("knowledge_questions"):
            text += "本轮同时处理 knowledge_questions，补足角色在断言之前的依据，或撤掉无依据的断言。"
        if self.kind == "local":
            text += "这是暂存副本，仅允许替换 allowed_ids 的文字，不得改变已修复事实与其余段落。"
        elif self.kind == "compression":
            text += (
                "这里是超长候选副本。仅精简重复解释与冗余修饰，使总长回到允许范围。"
                "保留 protected_repair 中已经实现的改动，严禁删掉对应线索。"
            )
        elif self.kind == "craft":
            text += (
                "用一个具体选择、反应或更符合人物的说法解决听觉问题。"
                "不能只替换同义词、让人物宣布感情或补旁白解释。无法改善时保留原文。"
            )
        return text + "\n" + json.dumps(self.brief, ensure_ascii=False)


def make_step(story, evaluation, *, hint=None, rescue=None):
    prior = evaluation
    source = story
    targets = select_targets(evaluation)
    kind = "repair"
    if hint:
        prior = deepcopy(evaluation)
        kind = "craft"
        uid = "craft-" + hint["axis"]
        while any(issue.issue_id == uid for issue in prior.issues):
            uid += "-1"
        task = EvaluationIssue(
            severity="minor",
            scope="local",
            issue_id=uid,
            issue_class="story_critical",
            impact="medium",
            dimension=CRAFT_AXES[hint["axis"]],
            evidence=hint["problem"] + "。听觉影响为" + hint["listener_effect"],
            action=hint["action"],
            acceptance_check=hint["acceptance_check"],
            evidence_refs=hint["evidence_refs"],
            segment_ids=hint["positions"],
            edit=dict(operation="replace", target_ids=hint["target_ids"], instruction=hint["action"]),
            edit_segment_ids=hint["positions"],
        )
        prior.issues.append(task)
        targets = [task]
    if rescue:
        kind = "compression"
        source, parent_eval = rescue
        target_id = parent_eval.fact_audit["character_check"]["issue_id"]
        targets = [i for i in parent_eval.actionable_issues() if i.issue_id == target_id]
        brief = repair_plan(parent_eval, targets)
        brief["protected_repair"] = [
            t for t in parent_eval.revision_review["targets"] if t["status"] == "resolved"
        ]
        brief["selected_ids"] = parent_eval.revision_review["selected_ids"]
    else:
        brief = repair_plan(prior, targets)
        brief["selected_ids"] = [i.issue_id for i in targets if i.issue_id]
        if hint:
            brief["craft"] = hint
    brief["protect_requirements"] = [
        r["requirement"] for r in prior.fact_audit.get("requirements", []) if r.get("status") == "satisfied"
    ]
    return EditStep(kind, source, prior, targets, brief)


def vetoes(previous_story, candidate_story, previous, candidate):
    """Keep all independent grounds, including evidence of pre-existing risk."""
    out = []

    def script(story):
        return [(s.type, s.speaker, s.text) for s in story.segments]

    if script(previous_story) == script(candidate_story):
        out.append(
            "正文、标题及角色未变，不能认定修复"
            if previous_story.title == candidate_story.title
            and previous_story.characters == candidate_story.characters
            else "可听正文未变，不能认定修复"
        )
    old, new = previous.fact_audit, candidate.fact_audit
    from .information_flow import new_doubts
    for finding in new_doubts(previous, candidate):
        out.append(f"{finding['speaker']} 的关键信息来源待核，{finding['reason']}")
    prior_counts = {(c["words"], c["declared"]) for c in old.get("literal_counts", [])}
    for item in new.get("literal_counts", []):
        if (item["words"], item["declared"]) not in prior_counts:
            out.append(f"新增引文字数错误，{item['quote']}实为{item['actual']}字")
    if (new.get("closure_check") or {}).get("classification_conflicts"):
        out.append("候选稿的终局事实与听觉判定存在未解决的分类冲突，保留上版待核")
    before, after = old.get("character_check", {}), new.get("character_check", {})
    if after.get("in_range") is False and before.get("in_range") is True:
        out.append(f"原稿篇幅合规，候选 {after['count']} 字符超出 {after['minimum']}–{after['maximum']}")
    old_pending = {key(v) for v in old.get("pending_hard_requirements", [])}
    pending = []
    for item in new.get("pending_hard_requirements", []):
        if key(item) in old_pending:
            continue
        if old_risk(item, candidate):
            continue
        pending.append(item)
    if pending:
        out.append("原已满足的硬要求在候选稿中未获确认：" + "；".join(sorted(pending)))
    review = candidate.revision_review
    for row in new.get("requirements", []):
        if row.get("status") != "violated":
            continue
        text = row["requirement"]
        if (
            any(same_clause(text, x) for x in pending)
            or old_risk(text, candidate)
            or any(
                same_clause(text, prior["requirement"]) and prior.get("status") == "violated"
                for prior in old.get("requirements", [])
            )
        ):
            continue
        out.append("候选出现未经证明属于旧稿的违反项：" + text)
    if review.get("valid") is False and review.get("error"):
        out.append("修订核验未完成，无法确认本次改动，保留上版")
    if review.get("valid"):
        if review.get("introduced_severe_ids"):
            out.append("确认新增严重退化 " + ", ".join(review["introduced_severe_ids"]))
        if review.get("uncertain_ids"):
            out.append("核验仍有待定项 " + ", ".join(review["uncertain_ids"]))
        if review.get("severity_escalations"):
            out.append("已有问题严重度升级")
    return out


def can_compress(evaluation, reasons, *, remaining, used):
    """Only a verified substantive repair disqualified solely by the measured upper bound."""
    check = evaluation.fact_audit.get("character_check", {})
    review = evaluation.revision_review
    if (
        used
        or remaining < 1
        or check.get("in_range") is not False
        or check.get("count", 0) <= check.get("maximum", 0)
        or not check.get("issue_id")
        or not review.get("valid")
        or review.get("severity_escalations")
        or review.get("uncertain_ids")
    ):
        return False
    repair = set(review.get("resolved_ids", [])).intersection(review.get("selected_ids", []))
    if not repair or not repair.difference({check["issue_id"]}):
        return False
    serious = set(review.get("introduced_severe_ids", []))
    if serious - {check["issue_id"]}:
        return False
    if not review.get("accepted") and not serious:
        return False
    return all(
        s.startswith("原稿篇幅合规") or (s.startswith("确认新增严重退化") and serious == {check["issue_id"]})
        for s in reasons
    )


def local_rescue(story, candidate, previous, step):
    """One bounded repair on a disposable copy; the baseline remains the retained draft."""
    from .quality_change import risk_or_doubt

    review = candidate.revision_review
    faults = set(review.get("introduced_severe_ids", ()))
    # A single concrete but disputed candidate issue can be isolated. It cannot
    # be promoted or counted as fixed until the final, stable-base verification.
    doubtful = set(review.get("uncertain_ids", ()))
    if not faults and len(doubtful) == 1:
        faults = doubtful
    if (len(faults) != 1 or not review.get("valid") or doubtful - faults
            or review.get("severity_escalations") or "quality_change" not in review
            or risk_or_doubt(review["quality_change"])[0] or not step
            or step.kind not in {"active", "repair", "targeted"}
            or step.brief.get("stages") or step.brief.get("question_id")
            or any(not v["verified"] for v in review.get("fact_checks", []))
            or candidate.fact_audit.get("pending_knowledge")
            or candidate.fact_audit.get("structure_barriers")
            or (candidate.fact_audit.get("closure_check") or {}).get("classification_conflicts")
            or candidate.fact_audit.get("character_check", {}).get("in_range") is False):
        return None
    targets = [i for i in candidate.actionable_issues() if i.issue_id in faults]
    if len(targets) != 1 or targets[0].edit.get("operation") != "replace":
        return None
    ids = set(targets[0].edit.get("target_ids", []))
    loc = [idx for idx, s in enumerate(story.segments) if s.segment_id in ids]
    if not 1 <= len(ids) <= 3 or len(loc) != len(ids) or loc[-1] - loc[0] + 1 != len(ids):
        return None
    scenes = (story.story_core or {}).get("scenes", [])
    if len(ids) > 1 and scenes and not any(
            s["segment_start"] <= loc[0] + 1 <= loc[-1] + 1 <= s["segment_end"] for s in scenes):
        return None
    # Preserve already verified repairs and the cited benefits, not just the old issue IDs.
    repaired = [r for r in review["targets"] if r["status"] == "resolved"]
    protection = {r["segment_id"] for t in repaired for r in t["candidate_evidence_refs"]}
    benefits = [r for r in review["quality_change"]["dimensions"].values() if r["verified"] > 0]
    creative = review.get("editorial_review", {})
    linked_gain = creative.get("verified_gain") and step.brief.get("editor")
    if not repaired and not benefits and not linked_gain:
        return None
    if linked_gain:
        protection.update(r["segment_id"] for r in creative.get("candidate_refs", []))
    protection.update(r["segment_id"] for r in step.brief.get("locked_lines", []))
    protection.update(step.brief.get("protected_ids", []))
    for item in benefits:
        protection.update(item["changed_ids"])
        if item["effect_ref"]["side"] == "candidate":
            protection.add(item["effect_ref"]["segment_id"])
    if protection & ids:
        return None
    brief = repair_plan(candidate, targets)
    brief.update(selected_ids=step.brief["selected_ids"], allowed_ids=sorted(ids),
                 protected_repair=repaired, preserved_ids=sorted(protection),
                 protected_gains=[r["dimension"] for r in benefits])
    brief["check_editor_gain"] = bool(linked_gain)
    brief["rescue_issue"] = targets[0].issue_id
    if step.kind == "targeted":
        brief["focused"] = True
        brief["parent_target"] = step.brief["signal"]
    if "editor" in step.brief:
        brief["original_goal"] = step.brief["editor"]
    return EditStep("local", story, previous, targets, brief)


def local_vetoes(step, story, review):
    allowed = set(step.brief["allowed_ids"])
    old, new = step.source.segments, story.segments
    if (len(old) != len(new) or story.characters != step.source.characters
            or any((a.type, a.speaker, a.segment_id) != (b.type, b.speaker, b.segment_id)
                   or (a.segment_id not in allowed and a.text != b.text) for a, b in zip(old, new))):
        return ["局部补救超出许可范围"]
    if not (changed_ids(step.source, story) & allowed):
        return ["补救位置没有实际变化"]
    if step.brief.get("check_editor_gain") and not review.get("editorial_review", {}).get("verified_gain"):
        return ["局部补救未保留原场景目标的真实收益"]
    protected = {r["issue_id"] for r in step.brief["protected_repair"]}
    if not protected.issubset(review.get("resolved_ids", [])):
        return ["局部补救丢失已核实的修复"]
    now = review.get("quality_change", {}).get("dimensions", {})
    if any(now.get(k, {}).get("verified", 0) <= 0 for k in step.brief["protected_gains"]):
        return ["局部补救没有重新证实原有质量改善"]
    return []
