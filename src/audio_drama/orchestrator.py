from __future__ import annotations

import json
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Optional

from openai import OpenAI as _OpenAI, APIConnectionError, APIStatusError

from .generator import generate_story, refine_story, Story, ensure_segment_ids
from .evaluator import evaluate_story, Evaluation, verify_revision
from .review_protocol import PROTOCOL, user_invariants, narrative_payload
from .error_metrics import count_audio_errors
from .speakability import measure
from .model_router import is_permanent_api_error
from .revision_policy import ReviewBudget, changed_ids
from . import rubric, scene_revision as scene
from .quality_change import decide_revision
from .revision_step import make_step, vetoes, can_compress, local_rescue, local_vetoes
from .active_revision import edit_history, propose, repeated_draft
from .editorial_choice import consider
from .information_flow import knowledge_gaps
from .targeted_revision import RepairQueue, writer_message, assign_directions
from . import retained_revision as retained
from . import staged_revision as staged, whole_revision as whole, whole_adjudication as recheck
from .agents import AgentRole, CollaborationTrace, summarize_evaluation, summarize_story


MAX_ITERATIONS = 5
FEEDBACK_WINDOW = 3
DEFAULT_THRESHOLD = rubric.DEFAULT_THRESHOLD


@dataclass
class IterationRecord:
    iteration: int
    story: Story
    evaluation: Evaluation
    feedback_delta: str
    accepted: bool = True
    phase: str = "initial"
    score_delta: float = 0.0
    decision: str = ""


@dataclass
class OrchestratorResult:
    story: Story
    evaluation: Evaluation
    iterations: List[IterationRecord]
    final_score: float
    passed: bool
    verification_calls: int = 0
    stop_reason: str = ""
    editorial_calls: int = 0
    seeded: bool = False
    followup_calls: int = 0
    technical_events: list[dict] = field(default_factory=list)

    @property
    def total_api_calls(self) -> int:
        # Logical calls; provider/format retries are recorded by the experiment runner.
        calls = sum(4 if r.evaluation.protocol_version == PROTOCOL else 2 for r in self.iterations)
        calls -= 3 * sum("reused_read" in r.evaluation.fact_audit for r in self.iterations)
        return calls - int(self.seeded and bool(self.iterations)) + self.verification_calls + self.editorial_calls + self.followup_calls


def merge_feedback(records: List[IterationRecord]) -> str:
    if not records:
        return ""

    recent = records[-FEEDBACK_WINDOW:]
    deltas = []

    seen_issues = set()
    for rec in reversed(recent):
        delta = rec.feedback_delta.strip()
        if not delta:
            continue

        lines = delta.split("\n")
        filtered_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped and not any(
                stripped.startswith(prefix)
                for prefix in ("【", "保持", "---")
            ):
                issue_key = stripped[:40]
                if issue_key not in seen_issues:
                    seen_issues.add(issue_key)
                    filtered_lines.append(line)
            else:
                filtered_lines.append(line)

        deltas.append("\n".join(filtered_lines))

    if not deltas:
        return ""

    if len(deltas) == 1:
        return deltas[0]

    parts = [deltas[0]]
    for i, old in enumerate(deltas[1:], 1):
        if old.strip():
            parts.append(f"\n--- 历史反馈（第 {i} 轮前）---\n{old}")
    return "\n".join(parts)


def release_barriers(evaluation: Evaluation, *, include_total=True) -> list[str]:
    """Expose all independent blockers; a low total alone does not explain a rejected candidate."""
    if rubric.is_shared(evaluation):
        return rubric.fact_barriers(evaluation) + rubric.decision_barriers(evaluation, include_total=include_total)
    audit = evaluation.fact_audit
    reasons = []
    if include_total and not evaluation.passed:
        reasons.append(f"总分 {evaluation.overall_score:g} 低于 {evaluation.pass_threshold:g}")
    reasons.extend(f"{k} 为 {s.score:g}，低于 4" for k, s in evaluation.dimensions.items() if s.score < 4)
    reasons.extend(i.evidence for i in evaluation.actionable_issues() if i.severity in {"critical", "major"})
    reasons.extend(audit.get("pending_hard_requirements", []))
    reasons.extend(knowledge_gaps(evaluation))
    if (audit.get("closure_check") or {}).get("classification_conflicts"):
        reasons.append("终局事实与听觉分类仍有冲突")
    if not audit.get("character_check", {}).get("in_range", True):
        reasons.append("篇幅未满足要求")
    for row in audit.get("requirements", []):
        if row.get("status") == "violated" or (row.get("causal_test") or {}).get("relation") == "uncertain":
            reasons.append(row.get("requirement") or "有未满足的要求或待核因果")
    return list(dict.fromkeys(reasons))


def _is_release_ready(evaluation: Evaluation) -> bool:
    return not release_barriers(evaluation, include_total=rubric.is_shared(evaluation))


def _revision_phase(evaluation: Evaluation) -> str:
    if not evaluation.actionable_issues():
        return "structural"
    structural_dimensions = {"premise_adherence", "plot_structure"}
    for issue in evaluation.actionable_issues():
        if issue.edit:
            if issue.edit.get("operation") != "replace" or not issue.edit.get("target_ids"):
                return "structural"
            continue
        if not issue.segment_ids or any(word in issue.action + issue.replacement for word in ("增加", "插入", "拆分", "合并", "新增片段", "删除片段")):
            return "structural"
        if issue.severity in {"critical", "major"} and (
            issue.scope == "global" or issue.dimension in structural_dimensions
        ):
            return "structural"
    return "detail"


def _revision_blocker(previous_story, candidate_story, previous, candidate):
    reasons = vetoes(previous_story, candidate_story, previous, candidate)
    return reasons[0] if reasons else ""


def _accept_revision(prev: Evaluation, new: Evaluation) -> tuple[bool, str]:
    """Use verified repairs and regression checks; retain count fallback for legacy callers."""
    if prev.protocol_version == PROTOCOL or new.protocol_version == PROTOCOL:
        review = new.revision_review
        if not review.get("valid"):
            return False, "修订核验无效或失败，保留已接受稿"
        return review.get("accepted") is True, review.get("decision", "未确认目标净修复")

    def _count(e: Evaluation, severity: str) -> int:
        return sum(1 for i in e.actionable_issues() if i.severity == severity)

    def _severe(e: Evaluation) -> int:
        return _count(e, "critical") + _count(e, "major")

    def _severe_dim(e: Evaluation, dimension: str) -> int:
        return sum(1 for i in e.actionable_issues()
                   if i.dimension == dimension and i.severity in {"critical", "major"})

    # 严重性升级不能被较低等级问题的减少抵消。
    if _count(new, "critical") > _count(prev, "critical"):
        return False, "critical 问题增加"
    if _count(new, "major") > _count(prev, "major"):
        return False, "major 问题增加"

    # 1) 硬约束退化：premise_adherence 的严重问题【相对增加】才判退化。
    #    不能只看 new 是否有 premise 严重问题——seed 本身就常带 premise major，
    #    refine 换个形式但没更糟时，应允许其它维度的消解被接受（否则弱 seed
    #    永远无法被改进，反馈循环又退化成重跑 seed）。
    if _severe_dim(new, "premise_adherence") > _severe_dim(prev, "premise_adherence"):
        return False, "premise_adherence 严重问题增加"

    # 2) 严重问题减少 → 接受
    if _severe(new) < _severe(prev):
        return True, "严重问题减少"

    # 3) 严重问题持平、轻微问题减少 → 接受
    if _severe(new) == _severe(prev) and _count(new, "minor") < _count(prev, "minor"):
        return True, "轻微问题减少"

    # 4) 问题数持平或增多 → 不主动接受
    return False, "问题未消解"


def run_loop(
    premise: str,
    character_specs: str = "",
    quality_threshold: float = DEFAULT_THRESHOLD,
    word_count: int = 1200,
    *,
    verbose: bool = True,
    on_iteration: Optional[callable] = None,
    enable_audio_eval: bool = False,
    trace: Optional[CollaborationTrace] = None,
    max_iterations: int = MAX_ITERATIONS,
    min_iterations: int = 1,
    writer_client: Optional[_OpenAI] = None,
    writer_model: Optional[str] = None,
    evaluator_client: Optional[_OpenAI] = None,
    evaluator_model: Optional[str] = None,
    enable_story_core: bool = True,
    refine_existing: bool = True,
    seed_story: Optional[Story] = None,
    hard_requirements: str = "",
    min_improvement: Optional[float] = None,
    stagnation_patience: int = 2,
    no_op_gate: bool = False,
    use_invariants: bool = True,
    specialized_causality: bool = True,
    revision_decision: bool = True,
    on_stage: Optional[callable] = None,
    active_revision: bool = False,
    metric_profile: str = rubric.PROFILE,
    targeted_revision: bool = True,
    staged_revision: bool = True,
    whole_revision: bool = False,
) -> OrchestratorResult:
    """Grade on the shared eight-axis scale. Frozen studies request the legacy scale explicitly."""
    if metric_profile not in (rubric.PROFILE, rubric.LEGACY):
        raise ValueError("未知评分量表")
    active_revision = bool(active_revision and refine_existing and revision_decision)
    whole_run = active_revision and whole_revision and metric_profile == rubric.PROFILE
    original_premise = premise
    repairs = RepairQueue()
    checkpoint = None
    extra_reads = []
    editorial_calls = 0
    records: List[IterationRecord] = []
    accepted_story: Optional[Story] = None
    accepted_eval: Optional[Evaluation] = None
    stagnant_rounds = 0
    verification_calls = 0
    stop_reason = "达到最大轮数"
    rejected_attempts = []
    budget = ReviewBudget()
    # Comparisons may spend saved editorial calls only. Never consume the factual follow-up budget.
    comparisons = ReviewBudget(remaining=0)
    # One pair of cold reads and one reversed comparison per loop. Neither can spend factual calls.
    cold_reads = ReviewBudget(remaining=2)
    tie_reads = ReviewBudget(remaining=2)
    local_used = False
    local = None
    saved_reads = {}
    technical_events = []
    rescue = None
    compressed = False
    craft_used = False
    recovery_used = False
    creative_streak = 0
    if hard_requirements.strip() and hard_requirements.strip() not in premise:
        premise = premise.rstrip() + "。" + hard_requirements.strip()

    max_iterations = max(1, int(max_iterations))
    min_iterations = max(1, min(int(min_iterations), max_iterations))
    stagnation_patience = max(1, int(stagnation_patience))
    if min_improvement is not None:
        warnings.warn("min_improvement 已弃用。循环按核验修复和连续回滚决定是否继续。",
                      DeprecationWarning, stacklevel=2)

    for iteration in range(1, max_iterations + 1):
        if verbose:
            print(f"\n{'=' * 50}")
            print(f" 第 {iteration} / {max_iterations} 轮迭代")
            print(f"{'=' * 50}")

        step = None
        hint = None
        use_editor = (active_revision and accepted_eval is not None
                      and accepted_eval.protocol_version == PROTOCOL and not rescue and not local)
        if accepted_eval is not None and refine_existing and not use_editor:
            if (revision_decision and not craft_used and accepted_eval.passed
                    and _is_release_ready(accepted_eval) and not rescue):
                hint = accepted_eval.fact_audit.get("craft_opportunity")
            if not (hint or rescue or local or accepted_eval.actionable_issues()):
                stop_reason = "无确证可执行问题，停止无目标改写"
                break
        if on_stage:
            on_stage(iteration, "begin", accepted_story, accepted_eval)
        if iteration == 1 and seed_story is not None:
            phase = "initial"
            feedback_delta = merge_feedback(records) if records else ""
            story = seed_story
            thinking, raw_content = "", ""
            writer_action = "use_unified_seed"
        elif accepted_story is None or not refine_existing:
            phase = "initial"
            feedback_delta = merge_feedback(records) if records else ""
            story, thinking, raw_content = generate_story(
                premise=premise,
                character_specs=character_specs,
                feedback_delta=feedback_delta,
                word_count=word_count,
                enable_story_core=enable_story_core,
                client=writer_client,
                model=writer_model,
            )
            writer_action = "generate_script"
        else:
            if no_op_gate and accepted_eval.protocol_version != PROTOCOL and count_audio_errors(accepted_story.segments) == 0:
                stop_reason = "旧协议 No-Op Gate"
                if verbose:
                    print("No-Op Gate: 无客观 audio error，保持原稿，停止修订")
                break
            focused = (not whole_run and targeted_revision and use_editor and rubric.is_shared(accepted_eval)
                       and (checkpoint is not None or rubric.fact_barriers(accepted_eval)))
            if whole_run and local is not None and local.brief.get("local_rescue"):
                step = local
                if on_stage:
                    on_stage(iteration, "local_repair", step.source, accepted_eval)
            elif whole_run and use_editor:
                if on_stage:
                    on_stage(iteration, "editing", accepted_story, accepted_eval)
                editorial_calls += 1
                try:
                    step = whole.plan(accepted_story, accepted_eval, records, premise=original_premise,
                                      cast=character_specs, hard=hard_requirements,
                                      client=evaluator_client, model=evaluator_model)
                except Exception as exc:
                    if is_permanent_api_error(exc):
                        raise
                    stop_reason = "整稿编辑未取得有效建议，保留已核实版本"
                    technical_events.append(dict(iteration=iteration, stage="editor", error=type(exc).__name__))
                    break
                if step.brief["editor"]["stop"]:
                    stop_reason = "编辑建议停笔，" + step.brief["editor"]["feedback"]
                    break
            elif focused:
                base = next(r.iteration for r in reversed(records) if r.accepted)
                if checkpoint is not None:
                    step = checkpoint.continuation(accepted_story, accepted_eval, base)
                    checkpoint = None
                else:
                    step = repairs.choose(accepted_story, accepted_eval)
                if not step:
                    stop_reason = "没有未尝试且不涉及保护区的局部目标，保留已核验版本"
                    break
                if on_stage:
                    on_stage(iteration, "editing", accepted_story, accepted_eval)
                if not step.brief.get("stages") and scene.needs_expansion(step):
                    scene.expand(step, repairs.protected)
                elif staged_revision and not step.brief.get("stages") and staged.needs_plan(step):
                    editorial_calls += 1
                    try:
                        stages = staged.plan_steps(step, premise, character_specs, max_iterations - iteration + 1,
                                                   client=evaluator_client, model=evaluator_model)
                        step = staged.prepare(step, stages, 1, base, base)
                    except (ValueError, ConnectionError, TimeoutError, APIConnectionError, APIStatusError) as exc:
                        if is_permanent_api_error(exc):
                            raise
                        stop_reason = "未取得权限匹配的修订方案，保留已核验版本"
                        technical_events.append(dict(iteration=iteration, stage="planning", error=type(exc).__name__))
                        break
                elif not staged_revision and len(step.brief["allowed_ids"]) > 1:
                    editorial_calls += 1
                    try:
                        directions = assign_directions(step, character_specs, client=evaluator_client,
                                                       model=evaluator_model)
                    except (ValueError, ConnectionError, TimeoutError, APIConnectionError, APIStatusError) as exc:
                        if is_permanent_api_error(exc):
                            raise
                        step.brief["directions_error"] = type(exc).__name__
                    else:
                        step.brief["directions"] = directions
                        step.brief["allowed_ids"] = [sid for sid, note in directions.items() if note != "保留"]
            else:
                step = local or make_step(accepted_story, accepted_eval, hint=hint, rescue=rescue)
            local = None
            # A protection is an invariant, not another work item. When the queue
            # empties, let the editor inspect the retained text under these locks.
            if use_editor and rubric.is_shared(accepted_eval) and not focused:
                scene.protected_step(step, repairs.protected)
            if use_editor and not focused and not whole_run:
                history = edit_history(records)
                if on_stage:
                    on_stage(iteration, "editing", accepted_story, accepted_eval)
                # Reuse an unscored first-read suggestion only once, and only on the text it concerns.
                doubts = step.brief["knowledge_questions"] = knowledge_gaps(accepted_eval)
                goal = accepted_eval.fact_audit.get("next_editor") if records[-1].accepted else None
                if goal and goal["stop"] and doubts:
                    goal = None
                if not goal:
                    editorial_calls += 1
                    try:
                        goal = propose(accepted_story, step, history, premise=premise,
                                       character_specs=character_specs, client=evaluator_client,
                                       model=evaluator_model)
                    except Exception as exc:
                        if is_permanent_api_error(exc):
                            raise
                        goal = dict(stop=True, error=type(exc).__name__, feedback="编辑意见未通过校验")
                else:
                    step.brief["editor_source"] = "first_read"
                    if not goal["stop"] and comparisons.remaining + len(comparisons.used) < 2:
                        comparisons.remaining += 1
                if goal["stop"]:
                    if not step.targets and not (doubts and rubric.is_shared(accepted_eval)):
                        stop_reason = ("主动编辑未完成，保留原稿" if goal.get("error")
                                       else "编辑建议停笔，" + goal["feedback"])
                        break
                    # An optional editor cannot cancel a mandatory factual repair.
                    step.brief["editor_fallback"] = goal
                else:
                    step.kind = "active"
                    if goal.get("scene") and rubric.is_shared(accepted_eval) and not rubric.fact_barriers(accepted_eval):
                        # Do not attach an unrelated optional repair to a single creative assignment.
                        step.targets = []
                        step.brief.update(tasks=[], selected_ids=[])
                    step.brief.update(editor=goal, prior_decisions=history)
            craft_used = craft_used or step.kind == "craft"
            compressed = compressed or step.kind == "compression"
            rescue = None
            from dataclasses import replace
            if step.brief.get("local_rescue"):
                phase = "detail"
                feedback_delta = retained.patch_message(step, character_specs)
            elif step.kind == "targeted":
                phase = "detail"
                render = staged.message if step.brief.get("stages") else writer_message
                feedback_delta = render(step.source, step.brief, character_specs)
            elif step.kind == "active":
                phase = "active"
                feedback_delta = json.dumps(step.brief, ensure_ascii=False)
            else:
                phase = "detail" if step.kind == "local" else _revision_phase(replace(step.verify_against, issues=step.targets))
                feedback_delta = step.message()
            if rejected_attempts and step.kind not in {"compression", "active", "local", "targeted"}:
                feedback_delta += "\n【被拒尝试记录】\n" + json.dumps(
                    rejected_attempts[-FEEDBACK_WINDOW:], ensure_ascii=False)
                feedback_delta += "\n仍从当前已接受稿修订。吸取以上失败原因，不要原样重复失败改法；逐项满足当前验收条件。"
            if verbose:
                print(
                    f"[Refiner] {phase} 修订，"
                    f"issues={len(accepted_eval.issues)}"
                )
            try:
                story, thinking, raw_content = refine_story(
                    current_story=step.source,
                    premise=premise,
                    character_specs=character_specs,
                    issues=[t.as_dict() for t in step.targets],
                    **({"allowed_ids": step.brief["allowed_ids"]}
                       if step.kind == "targeted" or step.brief.get("local_rescue") else {}),
                    **({"sparse": True} if phase == "detail" and accepted_eval.protocol_version == PROTOCOL else {}),
                    feedback_delta=feedback_delta,
                    phase=phase,
                    enable_story_core=enable_story_core,
                    invariants=(user_invariants(premise, character_specs) if use_invariants else None),
                    client=writer_client,
                    model=writer_model,
                )
            except (ValueError, ConnectionError, TimeoutError, APIConnectionError, APIStatusError) as exc:
                if (not rubric.is_shared(accepted_eval) or is_permanent_api_error(exc)):
                    raise
                stop_reason = "改稿未取得有效正文，保留已核实版本"
                technical_events.append(dict(iteration=iteration, stage=step.kind, error=type(exc).__name__))
                break
            writer_action = "refine_script"

        ensure_segment_ids(story, step.source if step else accepted_story, detail=phase == "detail")
        if step and step.kind in {"craft","compression","local","targeted"}:
            phase = step.kind

        if trace:
            trace.record(
                AgentRole.WRITER,
                writer_action,
                (
                    f"premise_chars={len(premise)}; "
                    f"feedback_chars={len(feedback_delta)}; phase={phase}"
                ),
                summarize_story(story),
                iteration=iteration,
                phase=phase,
                has_feedback=bool(feedback_delta.strip()),
            )

        if verbose:
            print(f"  标题: {story.title}")
            print(f"  角色: {len(story.characters)} 人, 片段: {len(story.segments)} 段")
            print(f"  对话占比: {story.dialogue_ratio:.0%}")
            print("[Evaluator] 评估中...")

        if on_stage:
            on_stage(iteration, "candidate", story, None)
        protocol_options = {} if specialized_causality else {"specialized_causality": False}
        active_options = (dict(active_review=True, prepare_editor=not whole_run and iteration < max_iterations and phase != "targeted")
                          if active_revision else {})
        # Only reuse pristine within-run reads, never the verdict for a different baseline.
        shared_run = metric_profile == rubric.PROFILE
        read_key = (json.dumps(narrative_payload(story, premise, character_specs), sort_keys=True,
                               ensure_ascii=False) if shared_run else None)
        if read_key in saved_reads:
            source, saved = saved_reads[read_key]
            evaluation = deepcopy(saved)
            evaluation.fact_audit["reused_read"] = source
        else:
            try:
                evaluation = evaluate_story(
                    story,
                    pass_threshold=quality_threshold,
                    metric_profile=metric_profile,
                    premise=premise,
                    character_specs=character_specs,
                    enable_story_core=enable_story_core,
                    client=evaluator_client,
                    model=evaluator_model,
                    **({"hard_requirements": hard_requirements} if hard_requirements else {}),
                    review_budget=budget,
                    **active_options,
                    **protocol_options,
                )
            except (ValueError, ConnectionError, TimeoutError, APIConnectionError, APIStatusError) as exc:
                if (accepted_eval is None or not shared_run or not rubric.is_shared(accepted_eval)
                        or is_permanent_api_error(exc)):
                    raise
                stop_reason = "候选评审未完成，保留已核实版本"
                technical_events.append(dict(iteration=iteration, stage="assessment", error=type(exc).__name__))
                break
            if shared_run and rubric.is_shared(evaluation):
                saved_reads[read_key] = (iteration, deepcopy(evaluation))

        evaluation.fact_audit["speakability_metrics"] = measure(story)
        evaluation.fact_audit["edit_plan"] = step.brief if step else {}
        evaluation.fact_audit["changed_ids"] = sorted(changed_ids(accepted_story,story)) if accepted_story else []
        evaluation.fact_audit["before_verification"] = dict(
            overall=evaluation.overall_score,
            dimensions={k:v.score for k,v in evaluation.dimensions.items()})
        if on_stage:
            on_stage(iteration, "graded", story, evaluation)
        if revision_decision and accepted_eval is not None and "reused_read" in evaluation.fact_audit:
            evaluation.revision_review = dict(valid=True, accepted=False, decision="正文重复，不重复计入收益",
                                              duplicate_of=evaluation.fact_audit["reused_read"])
        elif whole_run and step and step.brief.get("whole_script"):
            verification_calls += 1
            try:
                evaluation.revision_review = whole.verify(
                    accepted_story, story, accepted_eval, evaluation, step.brief, character_specs,
                    evaluator_client, evaluator_model)
            except Exception as exc:
                if is_permanent_api_error(exc):
                    raise
                evaluation.revision_review = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        elif revision_decision and accepted_eval is not None and evaluation.protocol_version == PROTOCOL:
            verification_calls += 1
            try:
                verify_revision(accepted_story, story, step.verify_against if step else accepted_eval, evaluation,
                    review_budget=budget, quality_budget=cold_reads,
                    selected_ids=step.brief["selected_ids"] if step else [],
                    editorial_goal=(step.brief.get("editor") or step.brief.get("original_goal")) if step else None,
                    rescue_story=step.source if step and step.kind == "compression" else None,
                    premise=premise, character_specs=character_specs,
                    client=evaluator_client, model=evaluator_model, **protocol_options)
            except Exception as exc:
                if is_permanent_api_error(exc):
                    raise
                evaluation.revision_review = {"valid": False, "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}"}
                if verbose:
                    print(f"[Verifier] 核验失败，保留旧稿：{exc}")

        if whole_run and rubric.is_shared(evaluation) and "reused_read" not in evaluation.fact_audit:
            def ask_again(kind, prompt, payload, validator):
                extra_reads.append(dict(iteration=iteration, kind=kind))
                return whole._review(prompt, payload, validator, evaluator_client, evaluator_model)

            try:
                if accepted_eval is not None and step and step.brief.get("whole_script"):
                    recheck.settle(accepted_story, story, accepted_eval, evaluation, step.brief,
                                   character_specs, ask_again)
                if accepted_eval is None or recheck.may_retain(evaluation):
                    recheck.calibrate(story, evaluation, premise, character_specs, ask_again)
            except Exception as exc:
                if is_permanent_api_error(exc):
                    raise
                # A missing read must never clear a dispute or promote an unverified script.
                technical_events.append(dict(iteration=iteration, stage="adjudication", error=type(exc).__name__))
                evaluation.fact_audit["release_check"] = dict(incomplete=True, reason=type(exc).__name__)
                if accepted_eval is not None:
                    evaluation.revision_review.update(valid=False, adjudication_error=type(exc).__name__)

        previous_score = rubric.decision_quality(accepted_eval or evaluation)
        score_delta = rubric.decision_quality(evaluation) - previous_score
        if accepted_eval is None:
            accepted = True
            decision = "initial accepted"
        elif not revision_decision:
            # T3 bypasses both the verifier and every secondary acceptance veto.
            # The release readiness check below intentionally stays active.
            accepted = True
            decision = "accept: 结构和普通评审有效，按消融配置直接保留，仍受发布门槛约束"
        elif whole_run and step and step.brief.get("whole_script"):
            outcome, reason = whole.decide(accepted_story, story, accepted_eval, evaluation,
                                           records, release_barriers)
            if outcome != "technical":
                try:
                    outcome, reason = retained.protect(
                        records, story, evaluation, step.brief, character_specs, ask_again, outcome, reason)
                    if (outcome in ("rollback", "hold") and not local_used
                            and iteration < max_iterations and "reused_read" not in evaluation.fact_audit):
                        local = retained.rescue_step(
                            accepted_story, story, accepted_eval, evaluation, step.brief,
                            iteration, character_specs, ask_again, outcome, reason)
                        if local is not None:
                            local_used = True
                            evaluation.revision_review["parent_decision"] = dict(outcome=outcome, reason=reason)
                            outcome = "rescue"
                            reason = "正式留稿不变，下一轮限域补救。" + local.brief["editor"]["core"]
                except Exception as exc:
                    if is_permanent_api_error(exc):
                        raise
                    # A failed optional rescue leaves the initial veto intact. A missing
                    # head-to-head review can never transfer the incumbent's position.
                    field = "comparison" if outcome == "accept" else "rescue_scope"
                    technical_events.append(dict(iteration=iteration, stage=field, error=type(exc).__name__))
                    evaluation.revision_review["protection_error"] = dict(stage=field, error=type(exc).__name__)
                    if outcome == "accept":
                        outcome, reason = "hold", "整稿对读缺少有效证据，保持历史留稿"
            accepted = outcome == "accept"
            evaluation.revision_review.update(outcome=outcome, decision=reason, accepted=accepted,
                                               blocked_by_rule=not accepted)
            decision = f"{outcome}: {reason}"
        else:
            eval_accepted, eval_reason = _accept_revision(accepted_eval, evaluation)
            review = evaluation.revision_review
            reasons = vetoes(accepted_story, story, accepted_eval, evaluation)
            reasons.extend(scene.guard_errors(step, story))
            if rubric.is_shared(evaluation) or (step and step.kind == "active"):
                prior_iteration = repeated_draft(story, records)
                if prior_iteration is not None:
                    reasons.append(f"可听正文实质重复第 {prior_iteration} 轮，没有新的修复")
            if step and step.kind == "local":
                reasons.extend(local_vetoes(step, story, review))
            if step and step.kind == "targeted":
                reasons.extend(repairs.vetoes(step, story))
                reasons.extend(staged.step_objections(step, review))
            if step and step.kind == "compression":
                protected={t["issue_id"] for t in step.brief["protected_repair"]}
                if (not protected.issubset(review.get("resolved_ids",[]))
                        or not evaluation.fact_audit.get("character_check",{}).get("in_range")):
                    reasons.append("压缩后未同时确认原修复与篇幅")
            if not rubric.is_shared(evaluation) and (accepted_eval.passed and _is_release_ready(accepted_eval)
                    and not (evaluation.passed and _is_release_ready(evaluation))):
                reasons.append("已有可发布稿，候选未通过发布门槛")
            review.update(verifier_accepted=eval_accepted, verifier_decision=eval_reason,
                          all_vetoes=reasons)
            # Early objections already guide another active edit. Save a comparison for a disputed stop.
            near_stop = (stagnant_rounds + 1 >= stagnation_patience or iteration + 1 == max_iterations)
            if (not rubric.is_shared(evaluation) and step and step.kind == "active" and accepted_eval.passed and _is_release_ready(accepted_eval)
                    and (not reasons or near_stop)):
                objection = consider(accepted_story, story, accepted_eval, evaluation,
                                     premise=premise, character_specs=character_specs, vetoes=reasons,
                                     remaining=max_iterations-iteration, prior_gains=creative_streak,
                                     budget=comparisons, client=evaluator_client, model=evaluator_model)
                if objection:
                    reasons.append(objection)
            if (step and step.kind in {"repair", "active"} and not local_used and release_barriers(accepted_eval)
                    and can_compress(evaluation, reasons, remaining=max_iterations-iteration, used=compressed)):
                rescue = (story, evaluation)
                reasons.append("仅篇幅超限，保留修复副本供下一轮压缩一次")
            if rubric.is_shared(evaluation):
                try:
                    outcome, reason = decide_revision(
                        accepted_story, story, accepted_eval, evaluation, reasons, premise=premise,
                        characters=character_specs, budget=tie_reads, client=evaluator_client, model=evaluator_model)
                except Exception as exc:
                    if is_permanent_api_error(exc):
                        raise
                    review["comparison_error"] = type(exc).__name__
                    outcome, reason = "technical", "同档盲读未完成，保留上版"
                if (not rescue and not local_used and not compressed and iteration < max_iterations
                        and outcome in {"rollback", "hold"} and not scene.guard_errors(step, story)):
                    local = local_rescue(story, evaluation, accepted_eval, step)
                    if local:
                        local_used = True
                        local.brief["writer_base"] = iteration
                        local.brief["retained_base"] = next(r.iteration for r in reversed(records) if r.accepted)
                        outcome, reason = "rescue", "暂存有已证收益的候选，仅补救一处可定位风险。原稿继续生效"
                if rescue:
                    outcome, reason = "rescue", "篇幅补救已暂存，原稿继续生效"
                if (outcome in {"rollback", "hold"} and step and step.kind == "targeted"
                        and staged.can_stage(step, evaluation, reasons, max_iterations - iteration)):
                    checkpoint = staged.Checkpoint(step, deepcopy(story), iteration)
                    review["parent_decision"] = reason
                    outcome, reason = "staged", "前置步骤有改动证据，暂存一次。保留稿不变，下一轮合并核验"
                accepted = outcome == "accept"
                review.update(outcome=outcome, accepted=accepted, decision=reason, blocked_by_rule=not accepted)
                decision = f"{outcome}: {reason}"
            else:
                if reasons:
                    eval_accepted, eval_reason = False, "；".join(reasons)
                    review.update(accepted=False, decision=eval_reason, blocked_by_rule=True)
                accepted = eval_accepted
                decision = ("accept: " if accepted else "rollback: ") + eval_reason

        if step and step.kind == "targeted":
            if checkpoint is None:
                repairs.finish(step, story, accepted, iteration, retained=accepted_story)
            if step.brief.get("stages"):
                evaluation.revision_review["dependency"] = dict(
                    number=step.brief["stage_number"], writer_base=step.brief["writer_base"],
                    scored_against=step.brief["retained_base"], staged=checkpoint is not None,
                    local_changes=sorted(changed_ids(step.source, story)))
            evaluation.revision_review["patch"] = dict(
                base=next(r.iteration for r in reversed(records) if r.accepted),
                target=step.brief["tasks"][0]["issue_id"], kept=accepted,
                changed=evaluation.fact_audit["changed_ids"], protected=dict(repairs.protected))
        if step and rubric.is_shared(evaluation) and revision_decision:
            if step.brief.get("expansion"):
                repairs.attempted.append(dict(iteration=iteration, signal=step.brief["signal"], accepted=accepted))
            if accepted and (step.kind in {"local", "compression"} or step.brief.get("expansion")):
                # This composite revision was also compared with the retained baseline.
                for row in evaluation.revision_review.get("targets", []):
                    if row["status"] == "resolved":
                        for ref in row["candidate_evidence_refs"]:
                            repairs.protected[ref["segment_id"]] = iteration
            evaluation.revision_review["task_execution"] = scene.progress_record(step, evaluation.revision_review)
            if step.brief.get("whole_script"):
                evaluation.revision_review["task_execution"]["task"] = step.brief["editor"]["feedback"]
        if accepted:
            accepted_story = story
            accepted_eval = evaluation
            stagnant_rounds = 0  # 已核实的修复视为进展
            creative_streak = (creative_streak + 1 if phase == "active"
                               and evaluation.revision_review.get("editorial_review", {}).get("verified_gain")
                               and not evaluation.revision_review.get("repair_accepted") else 0)
            rejected_attempts.clear()
        else:
            if not rescue and not local:
                stagnant_rounds += 1
            old_by_id = {s.segment_id: s for s in accepted_story.segments}
            changed = [{"segment_id": s.segment_id, "text": s.text} for s in story.segments
                       if s.segment_id not in old_by_id or s != old_by_id[s.segment_id]]
            rejected_attempts.append({"iteration": iteration, "reason": decision,
                "attempted_changes": changed,
                "removed_ids": sorted(set(old_by_id) - {s.segment_id for s in story.segments}),
                "verification": evaluation.revision_review,
                "remaining_targets": accepted_eval.revision_payload()})

        if evaluation.revision_review.get("outcome") == "technical":
            technical_events.append(dict(iteration=iteration, stage="verification", error=decision))
        if (active_revision and not accepted and stagnant_rounds >= stagnation_patience
                and iteration >= min_iterations and iteration < max_iterations and not recovery_used):
            disputed = evaluation.revision_review.get("comparison", {})
            if disputed.get("advisory_only") and disputed.get("outcome") == "candidate" and disputed.get("next_step"):
                evaluation.revision_review["retry_inside_budget"] = True
                recovery_used = True
        evaluation.fact_audit["followups"] = [*budget.used, *comparisons.used, *cold_reads.used, *tie_reads.used,
                                              *extra_reads]
        barriers = release_barriers(evaluation)
        evaluation.fact_audit["release_decision"] = dict(
            retained=accepted, eligible=not barriers, barriers=barriers,
            retained_eligible=not release_barriers(accepted_eval),
            retained_score=rubric.decision_quality(accepted_eval), retained_raw_score=accepted_eval.overall_score,
            pending_compression=bool(rescue), pending_local=bool(local), reason=decision)
        record = IterationRecord(
            iteration=iteration,
            story=story,
            evaluation=evaluation,
            feedback_delta=evaluation.prompt_delta,
            accepted=accepted,
            phase=phase,
            score_delta=round(score_delta, 3),
            decision=decision,
        )
        records.append(record)

        if trace:
            trace.record(
                AgentRole.EVALUATOR,
                "evaluate_and_feedback",
                summarize_story(story),
                summarize_evaluation(evaluation),
                iteration=iteration,
                critical_issues=evaluation.critical_issues,
                structured_issues=len(evaluation.issues),
                accepted=accepted,
                decision=decision,
                phase=phase,
            )

        if on_iteration:
            on_iteration(record)

        if verbose:
            status = "接受" if accepted else {"technical": "核验未完成", "hold": "待核",
                                              "rescue": "暂存", "staged": "分步暂存"}.get(
                evaluation.revision_review.get("outcome"), "回滚")
            print(
                f"  判定分: {rubric.decision_quality(evaluation)} / {quality_threshold}（单稿 {evaluation.overall_score}） "
                f"(delta={score_delta:+.3f}, {status})"
            )
            for key, dim in evaluation.dimensions.items():
                print(f"    {key}: {dim.score}")

        if local or rescue or checkpoint is not None:
            continue
        if active_revision and accepted_eval.protocol_version == PROTOCOL:
            # Publication is a floor. Only the last retained text may seed another open pass.
            if stagnant_rounds >= stagnation_patience and iteration >= min_iterations:
                # A contested veto may justify one last different proposal inside the existing round limit.
                if evaluation.revision_review.get("retry_inside_budget"):
                    continue
                stop_reason = "连续未确认进展或回滚"
                break
            continue
        if (accepted and revision_decision and refine_existing and iteration < max_iterations
                and not craft_used and accepted_eval.passed and _is_release_ready(accepted_eval)
                and accepted_eval.fact_audit.get("craft_opportunity")):
            continue
        if not release_barriers(accepted_eval) and iteration >= min_iterations:
            if verbose:
                print(f"\n第 {iteration} 轮达标，返回最后已接受版本。")
            return OrchestratorResult(
                story=accepted_story,
                evaluation=accepted_eval,
                iterations=records,
                final_score=rubric.decision_quality(accepted_eval),
                passed=True,
                verification_calls=verification_calls,
                stop_reason="达标且无确证严重问题",
                editorial_calls=editorial_calls,
                seeded=seed_story is not None, technical_events=technical_events,
                followup_calls=len(budget.used + comparisons.used + cold_reads.used + tie_reads.used + extra_reads),
            )

        stop_by_evaluator = (
            accepted_eval.stop_recommended
            and rubric.decision_quality(accepted_eval) >= quality_threshold
            and _is_release_ready(accepted_eval)
        )
        if iteration >= min_iterations and (
            stagnant_rounds >= stagnation_patience or stop_by_evaluator
        ):
            if verbose:
                reason = "Evaluator 建议停止" if stop_by_evaluator else "连续低收益或回滚"
                print(f"\n提前停止: {reason}。")
            stop_reason = "Evaluator 建议停止" if stop_by_evaluator else "连续未确认进展或回滚"
            break

    if verbose:
        print(
            f"\n返回最后已接受版本 "
            f"(score={rubric.decision_quality(accepted_eval)}, iterations={len(records)})"
        )

    final_eval = accepted_eval
    return OrchestratorResult(
        story=accepted_story,
        evaluation=final_eval,
        iterations=records,
        final_score=rubric.decision_quality(final_eval),
        passed=not release_barriers(final_eval),
        verification_calls=verification_calls,
        stop_reason=stop_reason,
        editorial_calls=editorial_calls,
        seeded=seed_story is not None, technical_events=technical_events,
        followup_calls=len(budget.used + comparisons.used + cold_reads.used + tie_reads.used + extra_reads),
    )
