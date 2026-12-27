"""One executable scene goal, protected repairs and auditable evidence checks."""
from __future__ import annotations

from .review_protocol import indexed_segments, validate_refs
from .revision_policy import same_clause

PLAN = """
本轮只交付一个可验证的场景任务。优先找出决定发生前缺失的代价、证据之前过早揭晓的答案、
已经得到信息但仍原地重复解释的段落，或承诺后缺少的实际行动。先问缺了这条信息谁就不能作决定。
时间、知情与物件来源先成立，才让人物行动。克制场景可用停顿或让步，不强加争执、事故、倒计时。
stop=false 时在 editor 内另给 scene 对象，包含 objective（一个可观察的行动或听觉结果）、
beats（1到5项，每项 segment_id 为当前正文编号，action 为该位置承担的具体作用）、
preserve（必须保留的事实或已有优点，非空字符串）。至少一个位置与 evidence_refs 相同。
可以联动铺垫、转折、回应，必须服务于同一个目标。若没有实质可改处就 stop=true。
"""

CHECK_SCENE = """
对 editorial_goal.scene 另在 editorial_review 内填写 task_status (met/partial/missed/uncertain)，
逐字引用原稿目标处和候选中改变行为的依据。任务执行与全篇净得失分开判断。
再填 tradeoff（非空文字），专查压缩导致的指代不清、声音线索丢失、口吻趋同、情绪突变和提前揭晓。
即使目标完成，若有确证的整体损失也须判 worse，不可用同一处好感抵销。无损失请说明核查过的具体内容。
"""

CHECK_FACTS = """
对 fact_transitions 中各项额外输出 fact_checks 数组。原稿与候选必须按同一尺度核实，
特别区分本人操作、口头指导和在场见证，承诺与完成，先前信号与真正触发行动的信号。
只核对条款要求的具体行为。每项含 id、previous_action、candidate_action（均写谁在什么条件下做了什么）、
previous_refs、candidate_refs（逐字引文数组）、reason、result（fixed/unchanged/uncertain）。
只有条件、行为人、动作、后果或所需证据有了对应的实质变化才可判 fixed。仅换一种解释不算。
"""


def normalize_scene(raw, story, refs):
    if not isinstance(raw, dict):
        raise ValueError("scene 须为对象")
    beats = raw.get("beats")
    if not isinstance(beats, list) or not 1 <= len(beats) <= 5:
        raise ValueError("一个场景任务允许一至五个关联位置")
    valid = {row["segment_id"] for row in indexed_segments(story)}
    def text(row, field):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"scene 缺少 {field}")
        return value.strip()
    steps = []
    for row in beats:
        if not isinstance(row, dict) or row.get("segment_id") not in valid:
            raise ValueError("scene 必须引用当前稿的实际片段")
        steps.append(dict(segment_id=row["segment_id"], action=text(row, "action")))
    if not {r["segment_id"] for r in steps}.intersection(r["segment_id"] for r in refs):
        raise ValueError("场景目标未覆盖编辑指出的原文")
    return dict(objective=text(raw, "objective"), beats=steps, preserve=text(raw, "preserve"))


def transitions(previous, candidate):
    """Check a positive reclassification even when the original issue has been renamed."""
    changes = []
    for old in previous.fact_audit.get("requirements", []):
        if old.get("status") not in {"violated", "uncertain"} or not old.get("requirement"):
            continue
        for row in candidate.fact_audit.get("requirements", []):
            if row.get("status") != "satisfied" or not same_clause(old["requirement"], row.get("requirement", "")):
                continue
            changes.append(dict(id=f"F{len(changes)+1}", clause=old["requirement"],
                                previous_refs=old.get("evidence_refs", []),
                                candidate_refs=row.get("evidence_refs", [])))
            break
    return changes


def fact_checks(rows, pending, before, after):
    from .active_revision import changed_evidence
    expected = {c["id"]: c for c in pending}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("fact_checks 须逐条回答所有改判条款")
    out = []
    for v in rows:
        if not isinstance(v, dict) or v.get("id") not in expected:
            raise ValueError("改判复核编号缺失或重复")
        clause = expected.pop(v["id"])
        if v.get("result") not in ("fixed", "unchanged", "uncertain") or any(
                not isinstance(v.get(k), str) or not v[k].strip()
                for k in ("previous_action", "candidate_action", "reason")):
            raise ValueError("改判复核需给出两版动作、判定与依据")
        left = validate_refs(v.get("previous_refs"), before)
        right = validate_refs(v.get("candidate_refs"), after)
        def linked(cited, supplied):
            return not supplied or bool({r["segment_id"] for r in cited} & {r["segment_id"] for r in supplied})
        verified = (v["result"] == "fixed" and linked(left, clause["previous_refs"])
                    and linked(right, clause["candidate_refs"])
                    and not same_clause(v["previous_action"], v["candidate_action"])
                    and changed_evidence(before, after, left, right))
        out.append(dict(id=v["id"], requirement=clause["clause"], verified=verified,
                        previous_action=v["previous_action"], candidate_action=v["candidate_action"],
                        result=v["result"], reason=v["reason"], previous_refs=left, candidate_refs=right))
    return out


def guard_lines(story, locks):
    return [dict(segment_id=s.segment_id, speaker=s.speaker, type=s.type, text=s.text)
            for s in story.segments if s.segment_id in locks]


def protected_step(step, locks):
    if not locks:
        return
    step.brief["locked_lines"] = guard_lines(step.source, locks)


def guard_errors(step, story):
    if not step or not step.brief.get("locked_lines"):
        return []
    rows = step.brief["locked_lines"]
    if guard_lines(story, {r["segment_id"] for r in rows}) != rows:
        return ["改动了已核实修复的原句、角色或先后顺序"]
    return []


def progress_record(step, review):
    """Task accomplishment is distinct from accepting a candidate or improving its score."""
    if not step:
        return {}
    plan = step.brief
    goal = plan.get("editor") or plan.get("original_goal") or {}
    ids = set(plan.get("selected_ids", []))
    question = plan.get("question_id")
    verdict = review.get("editorial_review", {})
    if not review.get("valid") or review.get("outcome") == "technical":
        result = "unrated"
    elif question:
        result = "met" if review.get("verified_question") == question else "missed"
    elif ids:
        done = ids.intersection(review.get("resolved_ids", []))
        result = "met" if ids == done else ("partial" if done else "missed")
    else:
        result = verdict.get("task_status", "met" if verdict.get("verified_gain") else "unrated")
    if any(not v["verified"] for v in review.get("fact_checks", [])):
        result = "uncertain"
    return dict(task=goal.get("scene", {}).get("objective") or goal.get("acceptance_check")
                or [t.get("acceptance") for t in plan.get("tasks", [])], status=result,
                selected=sorted(ids), question=question, retained=review.get("accepted", False))

def needs_expansion(step):
    """Do not bury a missing scene inside one or two oversized narration patches."""
    plan = step.brief
    if not plan.get("signal", {}).get("length") or not plan.get("minimum"):
        return False
    return plan["minimum"] - plan["count"] > 60 * len(plan["allowed_ids"])


def expand(step, locks):
    protected_step(step, locks)
    step.kind = "active"
    step.brief["expansion"] = (
        "原稿过短，允许围绕已有事件补足场景。先按原有角色和时空排清每一步实际行动、所需道具和结果，"
        "再补入可听的前后反应。保持已知信息、动作顺序、人物权限与结局。不得另起支线、隔天重演或堆砌解释。"
    )
