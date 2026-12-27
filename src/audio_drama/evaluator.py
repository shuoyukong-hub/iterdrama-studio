from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from typing import Optional as _Optional

from openai import OpenAI as _OpenAI, APIStatusError, APIConnectionError

from dialogue.Voice_Prompt import llm_chat, LLMOutputError
from .model_router import get_client, get_model, is_permanent_api_error
from .utils import extract_json_object
from .revision_policy import (clauses, is_header, terminal_cue, last_mention,
    merge_causal_trace, finalize_requirement, linked_requirement, creative_hint, changed_ids, key as clause_key, bind_actual_changes, separate_old_defect)


from .review_protocol import EVALUATOR_SYSTEM_PROMPT as LEGACY_EVALUATOR_SYSTEM_PROMPT
from . import rubric

EVALUATOR_SYSTEM_PROMPT = rubric.QUALITY_PROMPT


@dataclass
class DimensionScore:
    score: float
    comment: str
    tts_notes: str = ""


@dataclass
class EvaluationIssue:
    severity: str
    scope: str
    dimension: str
    segment_ids: List[int]
    evidence: str
    action: str
    impact: str = "high"  # high / medium / low / preference
    issue_class: str = "audio_critical"  # audio_critical / story_critical / text_only
    replacement: str = ""  # 方案4: 可直接替换/插入的改写文本
    issue_id: str = ""
    status: str = "confirmed"
    evidence_refs: List[Dict[str, str]] = field(default_factory=list)
    edit: Dict[str, Any] = field(default_factory=dict)
    edit_segment_ids: List[int] = field(default_factory=list)
    acceptance_check: str = ""
    audio_blocking: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "scope": self.scope,
            "dimension": self.dimension,
            "segment_ids": self.segment_ids,
            "evidence": self.evidence,
            "action": self.action,
            "impact": self.impact,
            "issue_class": self.issue_class,
            "replacement": self.replacement,
            "issue_id": self.issue_id,
            "status": self.status,
            "evidence_refs": self.evidence_refs,
            "edit": self.edit,
            "edit_segment_ids": self.edit_segment_ids,
            "acceptance_check": self.acceptance_check,
            "audio_blocking": self.audio_blocking,
        }


@dataclass
class StoryInvariant:
    """不可破坏的 story 结构事实（约束层，区别于 issue 的"要改什么"）。"""
    id: str
    constraint: str
    type: str = ""
    scope: List[str] = field(default_factory=list)
    severity: str = "critical"
    checkable: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "constraint": self.constraint,
            "scope": self.scope,
            "severity": self.severity,
            "checkable": self.checkable,
        }


@dataclass
class Evaluation:
    overall_score: float
    pass_threshold: float
    dimensions: Dict[str, DimensionScore]
    critical_issues: List[str]
    strengths: List[str]
    prompt_delta: str
    issues: List[EvaluationIssue] = field(default_factory=list)
    invariants: List[StoryInvariant] = field(default_factory=list)
    stop_recommended: bool = False
    confidence: float = 0.0
    missing_dims: List[str] = field(default_factory=list)
    protocol_version: str = "legacy"
    fact_audit: Dict[str, Any] = field(default_factory=dict)
    dimension_evidence: Dict[str, Any] = field(default_factory=dict)
    score_adjustments: List[Dict[str, Any]] = field(default_factory=list)
    revision_review: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        if rubric.is_shared(self):
            return rubric.summary(self)["ready"]
        return self.overall_score >= self.pass_threshold

    def as_dict(self) -> Dict[str, Any]:
        shared = rubric.is_shared(self)
        has_premise_metric = "premise_adherence" in self.dimensions
        weights = PREMISE_DIMENSION_WEIGHTS if has_premise_metric else DIMENSION_WEIGHTS
        return {
            "overall_score": self.overall_score,
            "pass_threshold": self.pass_threshold,
            "metric_profile": rubric.PROFILE if shared else ("premise_aware_7d_v1" if has_premise_metric else "legacy_6d_v1"),
            "dimension_weights": rubric.WEIGHTS.copy() if shared else weights,
            **({"assessment": rubric.summary(self)} if shared else {}),
            "dimensions": {
                k: {
                    "score": v.score,
                    "comment": v.comment,
                    **({"tts_notes": v.tts_notes} if v.tts_notes else {}),
                }
                for k, v in self.dimensions.items()
            },
            "critical_issues": self.critical_issues,
            "strengths": self.strengths,
            "prompt_delta": self.prompt_delta,
            "issues": [issue.as_dict() for issue in self.issues],
            "invariants": [inv.as_dict() for inv in self.invariants],
            "stop_recommended": self.stop_recommended,
            "confidence": self.confidence,
            "protocol_version": self.protocol_version,
            "fact_audit": self.fact_audit,
            "dimension_evidence": self.dimension_evidence,
            "score_adjustments": self.score_adjustments,
            "revision_review": self.revision_review,
        }

    def revision_payload(self) -> List[Dict[str, Any]]:
        return [issue.as_dict() for issue in self.actionable_issues()]

    def actionable_issues(self) -> List[EvaluationIssue]:
        return [i for i in self.issues if i.status == 'confirmed'
                and i.issue_class in {'audio_critical', 'story_critical'}]

    def revision_feedback(self) -> str:
        # Generate one consistent repair brief; do not leak excluded preferences via free text.
        return _issues_to_prompt_delta(self.actionable_issues(), self.strengths)


def build_evaluator_message(
    story_json: Dict[str, Any],
    premise: str = "",
    character_specs: str = "",
    enable_story_core: bool = True,
) -> str:
    chars = story_json.get("characters", [])
    segs = story_json.get("segments", [])

    char_lines = []
    for c in chars:
        char_lines.append(
            f"- {c.get('name', '?')} ({c.get('gender', '?')}, "
            f"{c.get('age_band', '?')}): {c.get('personality', '')}"
        )

    seg_lines = []
    for i, s in enumerate(segs, 1):
        tag = "💬" if s.get("type") == "dialogue" else "📖"
        seg_lines.append(f"[{i}] {tag} {s.get('speaker', '?')}: {s.get('text', '')}")

    seg_block = "\n".join(seg_lines)

    premise_block = ""
    if premise.strip():
        premise_block = f"【原始故事前提】\n{premise.strip()}\n\n"

    requested_character_block = ""
    if character_specs.strip():
        requested_character_block = f"【原始角色设定】\n{character_specs.strip()}\n\n"

    story_core_block = ""
    if enable_story_core and story_json.get("story_core"):
        story_core_block = "【故事核心与场景规划】\n" + json.dumps(story_json["story_core"], ensure_ascii=False, indent=2) + "\n\n"

    return (
        premise_block
        + requested_character_block
        + f"【故事标题】\n{story_json.get('title', '(无)')}\n\n"
        + "【故事声明的角色】\n" + "\n".join(char_lines) + "\n\n"
        + story_core_block
        + f"【故事片段（共 {len(segs)} 段）】\n{seg_block}\n\n"
        + "请按 SYSTEM 要求输出评估 JSON。"
    )


DIMENSION_WEIGHTS = {
    "character_consistency": 0.18,
    "dialogue_quality": 0.22,
    "plot_structure": 0.18,
    "logic_coherence": 0.20,
    "prose_quality": 0.10,
    "creativity": 0.12,
}

PREMISE_DIMENSION_WEIGHTS = {
    "premise_adherence": 0.18,
    "character_consistency": 0.12,
    "dialogue_quality": 0.22,
    "plot_structure": 0.15,
    "logic_coherence": 0.18,
    "prose_quality": 0.07,
    "creativity": 0.08,
}


CAUSAL_TERMS = r'最后一次|最后一声|终场那|末次|才会|才可|才让|才[能肯把将]|导致|触发|实际改变|才改变|促使|直接改变|后才|须靠|须因|须从|不能凭|(?:看到|听到|听见|只有)[^。；，]{0,32}才'


def contradicts_count(issue,lo,hi):
    """Reject explicit contradictory total-length claims, not per-line pacing feedback."""
    text=issue.get("evidence","")
    if not re.search(r'全文|正文|总字数|总字符|全剧|篇幅|全部片段|所有片段',text):
        return False
    return bool(re.search(rf'(?:超过|超出|多于|高于)(?:要求的|规定的)?\s*{hi}\s*字|(?:不足|低于|少于|未达到)\s*{lo}\s*字',text))


def length_bounds(premise):
    matches = re.findall(r"篇幅\s*[:：]?\s*(\d+)\s*[-–—~～至]\s*(\d+)\s*字(?:符)?", premise)
    if not matches:
        return None
    low, high = map(int, matches[-1])
    if not 0 < low <= high:
        raise ValueError("篇幅上下限无效")
    return low, high


def enforce_length(story, evaluation, bounds):
    """Make an explicit length constraint actionable even when the grader misses it."""
    if not bounds:
        return
    from .review_protocol import indexed_segments
    low, high = bounds
    rows = indexed_segments(story)
    count = sum(len(row["text"]) for row in rows)
    check = dict(minimum=low, maximum=high, count=count, in_range=low <= count <= high)
    evaluation.fact_audit["character_check"] = check
    if check["in_range"] or not rows:
        return
    action = f"在保留角色、因果与已满足要求的前提下，{'扩写' if count < low else '精简'}至 {low}–{high} 字符。"
    key = "measured-length"
    used = {issue.issue_id for issue in evaluation.issues}
    while key in used:
        key += "-1"
    check["issue_id"] = key
    evaluation.issues.append(EvaluationIssue(
        issue_id=key, severity="major", scope="global", dimension="premise_adherence",
        issue_class="story_critical", segment_ids=[1],
        evidence=f"正文合计 {count} 字符，要求 {low}–{high}，含标点，不含说话人标签。",
        evidence_refs=[dict(segment_id=rows[0]["segment_id"], quote=rows[0]["text"][:24])],
        action=action, acceptance_check=f"所有片段 text 长度之和在 {low}–{high} 之间。",
        edit=dict(operation="structural", target_ids=[], instruction=action),
    ))
    apply_evidence_caps(evaluation)


def pending_requirements(clauses, audited):
    """Require complete coverage of explicit user constraints. Uncertainty blocks release, not a forced rewrite."""
    norm=clause_key
    pending=[]
    for clause in clauses:
        if is_header(clause):continue
        target=norm(clause)
        if not target:continue
        covered=[False]*len(target)
        disputed=False
        for entry in audited:
            if is_header(entry.get("requirement","")):continue
            quote=norm(entry.get("requirement",""))
            if not quote or (quote not in target and target not in quote):continue
            if entry.get("status")!="satisfied":
                disputed=True
                continue
            if target in quote:covered=[True]*len(target)
            else:
                i=target.index(quote)
                covered[i:i+len(quote)]=[True]*len(quote)
        if disputed or not all(covered):pending.append(clause)
    return pending


def _merge_issues(primary, additional):
    """Keep the original IDs used by the audit and preserve distinct severe findings."""
    result = {row["issue_id"]: row for row in primary}
    for row in additional:
        key = row["issue_id"]
        if key in result:
            existing = result[key]
            strong = row["status"] == "confirmed" and row["issue_class"] != "text_only"
            if not strong:
                continue
            same = all(row.get(field) == existing.get(field) for field in
                       ("dimension", "severity", "status", "issue_class", "evidence_refs"))
            if same:
                continue
            # The closure pass often cites a subset of the same chain. Require the same
            # identifier, classification, target set and overlapping quotations.
            # A single edit may fix a multi-turn chain too. In that case require
            # matching operations, all the same turns and an exact shared quote;
            # a lone common line or a shared edit destination is not sufficient.
            dest = set(row.get("edit", {}).get("target_ids", []))
            cited = existing.get("evidence_refs", [])
            refs = row.get("evidence_refs", [])
            turns = {r["segment_id"] for r in refs}
            operation = row.get("edit", {}).get("operation")
            single_chain = (len(dest) == 1 and dest <= turns and bool(operation)
                            and operation == existing.get("edit", {}).get("operation")
                            and turns == {s["segment_id"] for s in cited}
                            and any(r in cited and r["quote"].strip() for r in refs))
            if ((len(dest) >= 2 or single_chain)
                    and dest == set(existing.get("edit", {}).get("target_ids", []))
                    and len(turns) >= 2
                    and all(row.get(k) == existing.get(k) for k in ("dimension", "severity", "status", "issue_class"))
                    and all(any(r["segment_id"] == s["segment_id"] and
                                (r["quote"] in s["quote"] or s["quote"] in r["quote"]) for s in cited)
                            for r in refs)):
                continue
            while key in result:
                key = "extra-" + key
            row = dict(row, issue_id=key)
        result[key] = row
    return list(result.values())


def evaluate_story(
    story: Any,
    pass_threshold: float = 4.0,
    *,
    premise: str = "",
    character_specs: str = "",
    enable_story_core: bool = True,
    enable_thinking: bool = False,
    max_new_tokens: int = 8192,
    temperature: float = 0.3,
    auto_fix: bool = True,
    max_retries: int = 2,
    client: _Optional[_OpenAI] = None,
    model: _Optional[str] = None,
    hard_requirements: str = "",
    specialized_causality: bool = True,
    review_budget=None,
    active_review: bool = False,
    prepare_editor: bool = False,
    metric_profile: str = rubric.PROFILE,
) -> Evaluation:
    if metric_profile not in (rubric.LEGACY, rubric.PROFILE):
        raise ValueError("未知评分量表 " + str(metric_profile))
    shared = metric_profile == rubric.PROFILE
    active_review = active_review or shared
    if hasattr(story, "as_dict"):
        story_dict = story.as_dict()
    elif isinstance(story, dict):
        story_dict = story
    else:
        raise TypeError(f"story 必须是 Story 或 dict，收到: {type(story)}")

    if client is None:
        client = get_client("evaluator")
    if model is None:
        model = get_model("evaluator")
    from .review_protocol import AUDIT_SYSTEM_PROMPT, CLOSURE_SYSTEM_PROMPT, narrative_payload
    if hard_requirements.strip() and hard_requirements.strip() not in premise:
        premise = premise.rstrip() + "。" + hard_requirements.strip()
    if not specialized_causality:
        from .review_protocol import AUDIT_GENERAL, CLOSURE_GENERAL
        AUDIT_SYSTEM_PROMPT, CLOSURE_SYSTEM_PROMPT = AUDIT_GENERAL, CLOSURE_GENERAL
    if shared:
        AUDIT_SYSTEM_PROMPT += rubric.FACT_RULES
        if specialized_causality:
            CLOSURE_SYSTEM_PROMPT += rubric.FACT_STANDARD
    payload = narrative_payload(story_dict, premise, character_specs)
    hard = clauses(hard_requirements)
    length_ranges = length_bounds(premise)
    if length_ranges:
        lo, hi = length_ranges
        count=sum(len(s["text"]) for s in story_dict["segments"])
        payload["actual_character_count"]=count
        payload["length_verified"]={"minimum":lo,"maximum":hi,"in_range":lo<=count<=hi}
        AUDIT_SYSTEM_PROMPT += "\n全文篇幅由程序精确检查并生成修订任务，无需另建全文字数问题。对白过长等局部问题照常核查。"
    if hard:
        payload["mandatory_requirements"]=hard
        AUDIT_SYSTEM_PROMPT += """
mandatory_requirements 是用户在验收栏逐条输入的硬要求，逐条照抄到 requirements 并检查所有子条件。
正文应使听众能辨识指定时点、发送人、通话建立或切换等明确动作。合乎上下文的等义表达或能唯一推算的时刻可接受。
若已通读且确定某必需信息未呈现（如要求指定钟点却只写先后顺序），缺失本身即可核实，判 violated，
引用相关场景原文并指出缺什么，关联 confirmed 的 major/story_critical 问题及可执行局部修订。
不得用“若是硬要求再补充”代替判定。只有证据确实有歧义才用 uncertain，不得虚构事实。
actual_character_count 是正文精确计数，直接用于篇幅验收。"""
    restricted = []
    if active_review:
        from .information_flow import INFORMATION_AUDIT, restricted_requirements
        restricted = restricted_requirements(hard)
        AUDIT_SYSTEM_PROMPT += INFORMATION_AUDIT
        if prepare_editor:
            from .active_revision import plan_with_closure
            CLOSURE_SYSTEM_PROMPT = plan_with_closure(CLOSURE_SYSTEM_PROMPT)
    closure = _json_review(CLOSURE_SYSTEM_PROMPT, payload,
        lambda d: _validate_closure(d, story_dict),
        client=client, model=model, max_retries=max_retries if auto_fix else 0,
        max_new_tokens=max_new_tokens, temperature=temperature)
    # Keep creative suggestions out of the audit, scoring and comparative verification.
    editor = closure.pop("editor", None)
    if active_review and restricted:
        payload["restricted_requirements"] = restricted
    # A separate full-text audit prevents the scoring task from spending its whole budget on style.
    excerpts = []
    for part in clauses(premise):
        if not part.strip():
            continue
        if not specialized_causality:
            excerpts.append(dict(requirement=part.strip()))
            continue
        item = dict(requirement=part.strip(), causal_test_required=bool(re.search(CAUSAL_TERMS, part)))
        cue = terminal_cue(part)
        if cue:
            last = last_mention(story_dict, cue)
            if last:
                item['required_terminal_ref'] = dict(segment_id=last['segment_id'], quote=last['text'])
        excerpts.append(item)
    def validate_online_audit(data, story, premise, characters):
        # A long audit may omit a nested causal record. Ask only about the
        # affected requirement and validate the merged audit by the same rules.
        checked = set()
        while True:
            try:
                checked_audit = _validate_audit(data, story, premise, characters, specialized_causality=specialized_causality)
                if length_ranges and lo<=count<=hi and any(contradicts_count(i,lo,hi) for i in checked_audit['issues']):
                    raise ValueError(f"正文程序计数为{count}，篇幅合格。请撤销错误的全文长度诊断。")
                for private_key in ("next_editor", "pending_knowledge", "editor_unavailable", "whole_open", "release_check",
                                    "resolved_knowledge"):
                    checked_audit.pop(private_key, None)
                # Populate computed fields in code only, never from an audit response.
                for name in ("adjudicated_scores", "verified_scores", "literal_counts", "reused_read", "structure_barriers", "character_check", "release_decision",
                             "pending_hard_requirements", "craft_opportunity", "quality_evidence"):
                    checked_audit.pop(name, None)
                if active_review:
                    from .information_flow import validate_scope, verify_sources
                    validate_scope(checked_audit, restricted)
                    verify_sources(checked_audit, story)
                return checked_audit
            except _CausalRowError as err:
                row = err.row
                if not specialized_causality or not auto_fix or row['requirement'] in checked:
                    raise
                if review_budget is not None and not review_budget.take("causal"):
                    raise
                checked.add(row['requirement'])
                def check_record(record):
                    if not isinstance(record, dict) or record.get('relation') not in {
                            'supported','substituted','uncertain'}:
                        raise ValueError('直接输出一个因果对象，relation使用指定英文枚举')
                    for key in ('expected_trigger','actual_trigger','effect','reason'):
                        if not isinstance(record.get(key), str) or not record[key].strip():
                            raise ValueError('因果对象缺少非空文本：'+key)
                    from .review_protocol import validate_refs
                    record['evidence_refs'] = validate_refs(record.get('evidence_refs'), story)
                    return record
                trace = _json_review(
                    '只独立核查所给的一条要求，阅读全部正文。直接输出唯一JSON对象，不套外层。'
                    '字段为expected_trigger、actual_trigger、effect、reason、relation、evidence_refs。'
                    '前三项是非空中文短语，说明指定诱因、真正依据和动作/知情结果。'
                    'relation只能是supported（要求的因果关系成立）、substituted（另一诱因取代它）、uncertain（无法证实）。'
                    '若题设指定忽略第一信号、遵循第二信号，照办就是supported。'
                    'evidence_refs是含segment_id和逐字quote的数组，须覆盖限定的时点。'
                    '若要求被违反，另填已列出的对应issue_id，若无对应问题则按提供的结构填new_issue。'
                    + (rubric.FACT_STANDARD if shared else ''),
                    {'requirement':row['requirement'],'segments':payload['segments'],
                     'existing_issues':data['issues'], 'issue_schema':ISSUE_SCHEMA},
                    check_record,client=client,model=model,
                    max_retries=1,max_new_tokens=max_new_tokens,temperature=temperature)
                merge_causal_trace(row, trace)
                if trace["relation"] == "substituted":
                    if isinstance(trace.get('new_issue'),dict):
                        data['issues'].append(trace['new_issue'])
                        row['issue_id'] = trace['new_issue'].get('issue_id')
                    else:
                        row['issue_id'] = trace.get('issue_id',row.get('issue_id'))

    from .review_protocol import ISSUE_SCHEMA
    if closure.get("classification_conflicts"):
        AUDIT_SYSTEM_PROMPT += (
            "\n终局记录中 classification_conflicts 未获确证。逐条回到原文检查。"
            "明确要求的可听事件缺失或主线矛盾应登记为 story_critical，沿用问题编号并举证。"
            "仅有听感偏好不得判成已确证的剧情漏洞。"
        )
    audit = _json_review(AUDIT_SYSTEM_PROMPT + '\n附有终局核查记录。同一问题沿用其issue_id，不重复新建；全文核对其证据。'
        + ('若提供required_terminal_ref，将它直接复制到对应causal_test.evidence_refs中，再判断此段实际诱因。' if specialized_causality else ''),
        {**payload, 'closure_check': closure,
         'requirement_excerpts': excerpts},
        lambda d: validate_online_audit(d, story_dict, premise, character_specs),
        client=client, model=model, max_retries=max_retries if auto_fix else 0,
        max_new_tokens=max_new_tokens, temperature=temperature)
    audit['issues'] = _merge_issues(audit['issues'], closure['issues'])
    audit['closure_check'] = closure
    if hard:audit['pending_hard_requirements']=pending_requirements(hard,audit['requirements'])
    if length_ranges:
        audit["character_check"]=dict(payload["length_verified"],count=count)
    if shared:
        # Q is a cold read, independent of G and the revision history.
        visible, validate = rubric.quality_request(story_dict, premise, character_specs)
        grade = _json_review(EVALUATOR_SYSTEM_PROMPT, visible, validate, client=client, model=model,
                             max_retries=max_retries if auto_fix else 0,
                             max_new_tokens=max_new_tokens, temperature=temperature)
        result = _parse_evaluation(dict(grade, issues=audit["issues"]), pass_threshold, rubric.WEIGHTS)
        from .review_protocol import PROTOCOL
        result.protocol_version = PROTOCOL
        result.fact_audit = audit
        audit["structure_barriers"] = rubric.structure_barriers(story_dict)
        audit["quality_evidence"] = {
            k: dict(boundary=v["boundary"], counter=v["counter"], anchor=rubric.ANCHORS[k][v["score"] - 1])
            for k, v in grade["dimensions"].items()}
        result.dimension_evidence = {k: v["evidence_refs"] for k, v in grade["dimensions"].items()}
        from .literal_counts import enforce
        enforce(story_dict, result)
        apply_evidence_caps(result)
        enforce_length(story_dict, result, length_ranges)
        _attach_editor(result, editor if prepare_editor else None, story_dict)
        return result
    user_msg = json.dumps({**payload, 'fact_audit': audit}, ensure_ascii=False)
    weights = PREMISE_DIMENSION_WEIGHTS if premise.strip() else DIMENSION_WEIGHTS

    messages = [
        {"role": "system", "content": LEGACY_EVALUATOR_SYSTEM_PROMPT + ("\n正文长度由程序逐字计数，length_verified 是确定结果。不含人物名、段号或 JSON。禁止另行估算、推翻或对合规篇幅扣分。" if length_ranges else "")},
        {"role": "user", "content": user_msg},
    ]

    def _attempt() -> Evaluation:
        thinking, content = llm_chat(
            model=client,
            tokenizer=None,
            messages=messages,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            temperature=temperature,
            model_name=model,
            json_mode=True,
        )
        json_str = extract_json_object(content)
        if json_str is None:
            raise ValueError(
                f"无法从 Evaluator 输出中提取 JSON。"
                f"content 前 200 字符: {content[:200]}"
            )
        data = json.loads(json_str)
        if length_ranges and lo<=count<=hi:
            for issue in [*data.get("issues",[]),*audit.get("issues",[])]:
                if contradicts_count(issue,lo,hi):
                    raise ValueError(f"正文程序计数为{count}，在{lo}至{hi}字符范围内。请撤销冲突的篇幅诊断与扣分。")
        result = _parse_protocol_evaluation(data, audit, story_dict, pass_threshold, weights)
        enforce_length(story_dict, result, length_ranges)
        _attach_editor(result, editor if active_review and prepare_editor else None, story_dict)
        return result

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return _attempt()
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            last_error = exc
            if not auto_fix or attempt >= max_retries:
                raise
            print(f"[Evaluator] 第 {attempt + 1} 次尝试失败: {exc}，重试中...")
            if isinstance(exc, LLMOutputError) and exc.finish_reason == "length":
                max_new_tokens = min(max_new_tokens * 2, 32768)
                messages.append({"role": "user", "content": "上次输出截断；压缩 comment 和反馈长度，输出完整 JSON。"})
            elif isinstance(exc, (APIStatusError, APIConnectionError)):
                # 可恢复的服务端错误按退避策略重试。
                time.sleep(2 * (attempt + 1))
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": f"上次输出格式有误：{exc}。请确保只输出一个合法 JSON 对象。",
                    }
                )
    raise last_error


def _attach_editor(result, editor, story):
    if editor is None:
        return
    from .active_revision import validate_goal
    try:
        goal = validate_goal(editor, story)
        if "screen" in goal:
            result.fact_audit["next_editor"] = goal
    except (ValueError, TypeError):
        result.fact_audit["editor_unavailable"] = True


def _json_review(system, payload, validate, *, client, model, max_retries=2,
                 max_new_tokens=8192, temperature=.2):
    messages = [{'role':'system','content':system},
                {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    for attempt in range(max_retries + 1):
        content = ''
        try:
            _, content = llm_chat(model=client,tokenizer=None,messages=messages,
                max_new_tokens=max_new_tokens,enable_thinking=False,
                temperature=temperature,model_name=model,json_mode=True)
            return validate(json.loads(content))
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            if attempt == max_retries:
                raise
            print(f'[EvidenceReview] 校验/调用失败，第{attempt+1}次重试：{type(exc).__name__}: {exc}')
            if isinstance(exc,(APIStatusError,APIConnectionError)):
                time.sleep(2*(attempt+1))
            else:
                if isinstance(exc,LLMOutputError) and exc.finish_reason=='length':
                    max_new_tokens=min(max_new_tokens*2,32768)
                if content:
                    messages.append({'role':'assistant','content':content})
                messages.append({'role':'user','content':f'上次输出校验失败：{exc}。请修正并重发完整JSON，证据只能逐字引用所给片段。'})


def _validate_closure(data, story):
    from .review_protocol import normalize_protocol_issue, validate_refs
    if not isinstance(data, dict) or not isinstance(data.get('state_tracks'), list) or not isinstance(data.get('issues'), list):
        raise ValueError('终局核查缺少state_tracks/issues')
    # A confirmed audio label without a demonstrated listening blocker becomes
    # uncertain in the common validator. Keep the associated track consistent.
    original = data["issues"]
    import copy
    if not all(isinstance(t, dict) for t in data["state_tracks"]):
        raise ValueError("终局状态轨迹须为对象")
    data = dict(data, state_tracks=copy.deepcopy(data["state_tracks"]))
    data.pop("classification_conflicts", None)
    data["issues"] = [normalize_protocol_issue(i, story) for i in original]
    ids = [i['issue_id'] for i in data['issues']]
    if len(ids) != len(set(ids)):
        raise ValueError('终局问题ID重复')
    downgraded = {
        item["issue_id"]: raw for raw, item in zip(original, data["issues"])
        if raw.get("status") == "confirmed" and raw.get("issue_class") == "audio_critical"
        and raw.get("audio_blocking") is not True and item["status"] == "uncertain"
    }
    for track in data['state_tracks']:
        track.pop("pending_issue_ids", None)
        track.pop("raw_ending_status", None)
        if (track.get('ending_status') not in {'supported', 'gap', 'uncertain'}
                or not isinstance(track.get("events"), list) or not track["events"]
                or any(not isinstance(event, dict) for event in track["events"])):
            raise ValueError('终局状态或事件列表无效')
        cited = set()
        for event in track['events']:
            if event.get('kind') not in {'observed', 'reported', 'planned'} or not str(event.get('state','')).strip():
                raise ValueError('终局事件须区分发生/声称/计划')
            event['evidence_refs'] = validate_refs(event.get('evidence_refs'), story)
            cited.update(r['segment_id'] for r in event['evidence_refs'])
        if track["ending_status"] != "gap":
            continue
        related = [i for i in data["issues"]
                   if cited.intersection(r["segment_id"] for r in i["evidence_refs"])]
        if any(i["status"] == "confirmed" for i in related):
            continue
        pending = [i["issue_id"] for i in related if i["issue_id"] in downgraded]
        if not pending:
            raise ValueError("终局断点缺少对应确证问题")
        # Only the validator's own downgrade is recoverable. Never fabricate
        # a confirmed defect, grant a pass or infer a missing sound from taste.
        track.update(raw_ending_status="gap", ending_status="uncertain",
                     pending_issue_ids=pending)
        data.setdefault("classification_conflicts", []).append({
            "entity": str(track.get("entity", "")),
            "issue_ids": pending,
            "issues": [{"issue_id": ident, "original_status": "confirmed",
                        "original_class": "audio_critical",
                        "audio_blocking": downgraded[ident].get("audio_blocking")}
                       for ident in pending],
            "reason": "终局缺口只关联到未证实阻碍听懂的声音问题，留待全文复核，不能直接放行。",
        })
    return data


class _CausalRowError(ValueError):
    def __init__(self, row, message):
        super().__init__(message)
        self.row = row


def _validate_audit(data, story, premise, character_specs, *, specialized_causality=True):
    from .review_protocol import normalize_protocol_issue, validate_refs
    if not isinstance(data,dict) or not isinstance(data.get('issues'),list):
        raise ValueError('事实核查缺少issues数组')
    data['issues']=[normalize_protocol_issue(i,story) for i in data['issues']]
    checks=data.get('checks')
    if not isinstance(checks,list) or not checks:
        raise ValueError('事实核查缺少checks')
    categories=set()
    for check in checks:
        if check.get('status') not in {'consistent','contradiction','unknown'}:
            raise ValueError('事实核查状态非法')
        categories.add(check.get('category'))
        check['evidence_refs']=validate_refs(check.get('evidence_refs'),story)
        if check['status']=='contradiction' and not any(i['status']=='confirmed' and
            {r['segment_id'] for r in i['evidence_refs']} & {r['segment_id'] for r in check['evidence_refs']}
            for i in data['issues']):
            raise ValueError('矛盾核查缺少对应确证issue')
    if not {'causality','knowledge','requirements','speakability'} <= categories:
        raise ValueError('checks必须覆盖causality/knowledge/requirements/speakability')
    requirements=data.get('requirements')
    if not isinstance(requirements,list) or ((premise.strip() or character_specs.strip()) and not requirements):
        raise ValueError('缺少逐项前提核对')
    requirements[:]=[r for r in requirements if not (isinstance(r,dict) and isinstance(r.get("requirement"),str) and is_header(r["requirement"]))]
    issues_by_id = {issue['issue_id']: issue for issue in data['issues']}
    if (premise.strip() or character_specs.strip()) and not requirements:
        raise ValueError('缺少实质前提核对')
    if specialized_causality:
        causal_terms = CAUSAL_TERMS
        excerpts = [r['requirement'].strip().strip('。！？；') for r in requirements
                    if isinstance(r, dict) and isinstance(r.get('requirement'), str)]
        for clause in clauses(premise):
            markers = re.findall(causal_terms, clause)
            if markers and not any((excerpt in clause or clause.strip() in excerpt)
                                   and any(m in excerpt for m in markers) for excerpt in excerpts):
                raise ValueError('遗漏指定因果要求：'+clause.strip())
    for req in requirements:
        quote=req.get('requirement')
        if not isinstance(quote,str) or not quote.strip() or quote not in premise+'\n'+character_specs:
            raise ValueError(f'requirement {quote!r} 不是输入逐字摘录。直接复制requirement_excerpts中对应原文，保留姓名和标点。')
        if req.get('status') not in {'satisfied','violated','uncertain'}:
            raise ValueError('requirement状态非法')
        req['evidence_refs']=validate_refs(req.get('evidence_refs'),story)
        if not specialized_causality:
            req.pop('causal_test', None)
        finalize_requirement(req,story)
        causal = req.get('causal_test')
        terminal = None
        mentions = []
        if specialized_causality and (causal is not None or re.search(causal_terms, quote)):
            if not isinstance(causal, dict) or not all(
                isinstance(causal.get(k), str) and causal[k].strip()
                for k in ('expected_trigger', 'actual_trigger', 'effect')
            ):
                raise _CausalRowError(req, f'在要求 {quote!r} 的同一对象里写 causal_test，含非空字符串expected_trigger、actual_trigger、effect，及relation、evidence_refs')
            expected_status = {'supported':'satisfied', 'substituted':'violated', 'uncertain':'uncertain'}
            relation = causal.get('relation')
            if (relation not in expected_status or (relation=='substituted' and req['status']!='violated')
                    or (relation=='uncertain' and req['status']=='satisfied')):
                raise _CausalRowError(req, f'因果证据结论与硬要求状态不一致：{quote!r} 得到relation={causal.get("relation")!r}、'
                                 f'status={req["status"]!r}。实际诱因被替代必须判违反。其他子条件独立验收。')
            causal['evidence_refs'] = validate_refs(causal.get('evidence_refs'), story)
            terminal = terminal_cue(quote)
            if terminal:
                from .review_protocol import indexed_segments
                cue = terminal
                event = last_mention(story, cue)
                mentions = [event] if event else []
                if mentions and not any(ref['segment_id'] == mentions[-1]['segment_id']
                                        for ref in causal['evidence_refs']):
                    raise ValueError(f'须核查末次{cue}：请引用{mentions[-1]["segment_id"]}，并解释结尾的实际行动依据')
                if causal['relation'] == 'supported' and cue not in causal['actual_trigger']:
                    raise ValueError(f'指定诱因{cue}与所填实际诱因不同；若被其他信号替代应判violated并给出issue')
        if req['status'] == 'violated':
            issue_id = req.get('issue_id')
            issue = issues_by_id.get(issue_id) if isinstance(issue_id, str) else None
            if not issue or issue['status'] != 'confirmed' or issue['severity'] not in {'major', 'critical'} or issue['issue_class'] == 'text_only':
                raise ValueError('违反硬要求必须用issue_id指向可修订的确证major或critical问题')
            if not str(req.get('reason') or '').strip():
                raise ValueError('必须说明关联问题如何违反该项要求')
            segments = {ref['segment_id'] for ref in issue['evidence_refs']}
            if not any(ref['segment_id'] in segments for ref in req['evidence_refs']):
                raise ValueError('硬要求与关联问题缺少共同证据片段')
            if causal and terminal and mentions and issue['edit']['operation'] == 'replace':
                # Allow a local revision to edit the decisive scene as well as its setup.
                sid = mentions[-1]['segment_id']
                if sid not in issue['edit']['target_ids']:
                    issue['edit']['target_ids'].append(sid)
                    issue['edit_segment_ids'].append(
                        next(i for i,s in enumerate(indexed_segments(story),1) if s['segment_id']==sid))
                    issue['edit']['instruction'] += '；同步核对并按需修改末次事件所在片段'+sid
    ids=[i['issue_id'] for i in data['issues']]
    if len(ids)!=len(set(ids)):
        raise ValueError('issue_id必须唯一')
    return data


def _parse_protocol_evaluation(data, audit, story, threshold, weights):
    from .review_protocol import PROTOCOL, normalize_protocol_issue, validate_refs
    if not isinstance(data,dict) or not isinstance(data.get('dimensions'),dict):
        raise ValueError('缺少维度评分')
    evidence={}
    for key in weights:
        dim=data['dimensions'].get(key)
        if not isinstance(dim,dict) or not str(dim.get('comment','')).strip():
            raise ValueError(f'{key}缺少评分理由')
        value=float(dim['score'])
        if not math.isfinite(value) or not 0<=value<=5 or abs(value*10-round(value*10))>1e-6:
            raise ValueError(f'{key}分数须为0~5，步长0.1')
        evidence[key]=validate_refs(dim.get('evidence_refs'),story)
    if not isinstance(data.get('issues'),list):
        raise ValueError('评分缺少issues数组')
    # Confirmed audit defects cannot silently vanish in the scoring pass.
    issues = _merge_issues(audit['issues'], [normalize_protocol_issue(raw,story) for raw in data['issues']])
    parsed=dict(data,issues=issues,critical_issues=[],invariants=[],prompt_delta='')
    result=_parse_evaluation(parsed,threshold,weights)
    result.protocol_version=PROTOCOL
    result.fact_audit=audit
    hint = creative_hint(data.get("craft_opportunity"), story)
    if hint:
        result.fact_audit["craft_opportunity"] = hint
    result.dimension_evidence=evidence
    apply_evidence_caps(result)
    return result


def apply_evidence_caps(evaluation):
    """Make the numerical rubric agree with confirmed defects; record every adjustment."""
    if rubric.is_shared(evaluation):
        # Never adjust Q with a fact penalty or a comparative credit.
        evaluation.overall_score = sum(v.score for v in evaluation.dimensions.values()) / 8
        evaluation.critical_issues = [i.evidence for i in evaluation.actionable_issues() if i.severity == "critical"]
        evaluation.prompt_delta = evaluation.revision_feedback()
        return
    weights=PREMISE_DIMENSION_WEIGHTS if 'premise_adherence' in evaluation.dimensions else DIMENSION_WEIGHTS
    for key,dim in evaluation.dimensions.items():
        severity={i.severity for i in evaluation.actionable_issues() if i.dimension==key}
        cap=2.9 if 'critical' in severity else 3.9 if 'major' in severity else 5.
        if dim.score>cap:
            evaluation.score_adjustments.append({'dimension':key,'raw_score':dim.score,
                'score':cap,'reason':'与已确认缺陷等级保持一致'})
            dim.score=cap
    evaluation.overall_score=round(sum(evaluation.dimensions[k].score*w for k,w in weights.items()),2)
    evaluation.critical_issues=[i.evidence for i in evaluation.actionable_issues() if i.severity=='critical']
    evaluation.prompt_delta=evaluation.revision_feedback()


def verify_revision(previous_story, candidate_story, previous_eval, candidate_eval, *,
                    premise='', character_specs='', client=None, model=None, specialized_causality=True,
                    review_budget=None, rescue_story=None, selected_ids=None, editorial_goal=None, quality_budget=None):
    from .review_protocol import VERIFY_SYSTEM_PROMPT, narrative_payload
    client=client if client is not None else get_client('evaluator')
    model=model or get_model('evaluator')
    from .focused_review import check_omissions, check_credit, check_origin_disputes

    def ask(system, body, validate):
        return _json_review(system,body,validate,client=client,model=model)

    check_omissions(previous_eval,candidate_eval,candidate_story,ask,review_budget)
    payload={'premise':premise,'requested_characters':character_specs,
        'previous':narrative_payload(previous_story,premise,character_specs),
        'candidate':narrative_payload(candidate_story,premise,character_specs),
        'targets':previous_eval.revision_payload(),
        'candidate_issues':candidate_eval.revision_payload()}
    payload.update(previous_count=previous_eval.fact_audit.get("character_check"),
                   candidate_count=candidate_eval.fact_audit.get("character_check"),
                   changed_ids=sorted(changed_ids(previous_story,candidate_story)),
                   primary_targets=selected_ids or [])
    if rescue_story is not None:
        payload["protected_repair"]=narrative_payload(rescue_story,premise,character_specs)
    prompt = VERIFY_SYSTEM_PROMPT
    shared = rubric.is_shared(candidate_eval)
    from .information_flow import KNOWLEDGE_REVIEW, knowledge_questions, verify_knowledge_repairs
    questions = knowledge_questions(previous_eval) if shared else {}
    if shared != rubric.is_shared(previous_eval):
        raise ValueError("两版评分量表不同，须在同一量表下重评")
    if shared:
        from .review_protocol import VERIFY_BASE, ISSUE_SCHEMA
        from .quality_change import IMPACTS, axes_to_check, validate_impacts, measure
        axes = axes_to_check(previous_eval, candidate_eval)
        payload["impact_axes"] = axes
        prompt = VERIFY_BASE + IMPACTS + rubric.standards(axes) + "\nadditional_regressions 结构如下\n" + ISSUE_SCHEMA
        if questions:
            prompt += KNOWLEDGE_REVIEW
            payload["knowledge_questions"] = list(questions.values())
    plan = candidate_eval.fact_audit.get("edit_plan", {}) if shared else {}
    from . import scene_revision as scene
    flips = scene.transitions(previous_eval, candidate_eval) if shared else []
    if flips:
        payload["fact_transitions"] = flips
        prompt += scene.CHECK_FACTS
    if plan.get("focused"):
        payload["single_repair"] = dict(issue_ids=selected_ids or [], question_id=plan.get("question_id"))
        prompt += ("\n本次只派发 single_repair 中一个目标，仍须完整复核所有旧问题与新增风险。"
                   "未更改且确认为旧有的问题填 unresolved，不得因未被选中就判已修好或不确定。"
                   "注意 targets 用旧编号，candidate_issues 用新编号。不同轮相同编号未必同一问题。"
                   "未改动的旧知情疑点仍在时，填 unresolved 并引用原断言，切勿误报为已修复。")
    if plan.get("stages"):
        from .staged_revision import CHECKS, milestones, verify_steps
        payload["milestones"] = milestones(plan)
        prompt += CHECKS
    if editorial_goal:
        from .active_revision import VERIFY, decide, validate_verdict
        prompt += VERIFY
        payload["editorial_goal"] = editorial_goal
        if editorial_goal.get("scene"):
            prompt += scene.CHECK_SCENE

    def validate(data):
        result = _validate_revision_review(data, previous_story, candidate_story, previous_eval,
                                           candidate_eval, specialized_causality=specialized_causality)
        if shared:
            result["knowledge_repairs"] = verify_knowledge_repairs(
                questions, result.get("knowledge_repairs"), previous_story, candidate_story)
            result["dimension_impacts"] = validate_impacts(result.get("dimension_impacts"), axes,
                                                          previous_story, candidate_story)
        if not flips:
            result.pop("fact_checks", None)
        else:
            result["fact_checks"] = scene.fact_checks(data.get("fact_checks"), flips, previous_story, candidate_story)
        if plan.get("stages"):
            result["milestone_checks"] = verify_steps(result.get("milestone_checks"), plan,
                                                       previous_story, candidate_story)
        if editorial_goal:
            return validate_verdict(result, editorial_goal, previous_story, candidate_story)
        return result

    review = _json_review(prompt, payload, validate, client=client, model=model)
    check_origin_disputes(previous_story,candidate_story,previous_eval,candidate_eval,review,ask,review_budget)
    review["raw_targets"] = [dict(t, status=t.get("raw_status", t["status"])) for t in review["targets"]]
    review["selected_ids"] = list(selected_ids or [])
    bind_actual_changes(previous_story,candidate_story,previous_eval,review)
    if shared:
        from .active_revision import changed_evidence
        old_issues = {t.issue_id: t for t in previous_eval.actionable_issues()}
        measured = previous_eval.fact_audit.get("character_check", {}).get("issue_id")
        for row in review["targets"]:
            if row["status"] != "resolved" or row["issue_id"] == measured:
                continue
            counts = previous_eval.fact_audit.get("literal_counts", [])
            if any(c["issue_id"] == row["issue_id"] and any(
                    t["words"] == c["words"] and t["declared"] == c["declared"]
                    for t in candidate_eval.fact_audit.get("literal_counts", [])) for c in counts):
                row.update(status="uncertain", reason="复算后引文字数仍不相符")
                continue
            old_refs = old_issues[row["issue_id"]].evidence_refs
            if not changed_evidence(previous_story, candidate_story, old_refs, row["candidate_evidence_refs"]):
                row.update(status="uncertain", reason="修复引文没有命中实质改动，不能用同一动作的改判代替修复")
    candidate_eval.revision_review=review
    reconcile_revision_review(candidate_eval,previous_eval,candidate_story,review)
    review.pop("deferred_knowledge_ids", None)
    review.pop("verified_question", None)
    if questions:
        deferred = []
        if plan.get("focused"):
            from .targeted_revision import carry_unchanged_questions
            deferred = carry_unchanged_questions(previous_story, candidate_story, questions, candidate_eval, review, plan)
            review["deferred_knowledge_ids"] = deferred
        unresolved = [v["question_id"] for v in review["knowledge_repairs"]
                      if not v["verified"] and v["question_id"] not in deferred]
        if unresolved:
            review["uncertain_ids"].extend(unresolved)
            review.update(accepted=False, decision="旧稿角色知情问题未证实修复")
        elif (plan.get("focused") and plan.get("question_id") in questions
              and not review["selected_ids"] and not review["introduced_severe_ids"]
              and not review["severity_escalations"] and not review["uncertain_ids"]
              and not review["new_minor_count"] and not any(
                  p["claim"] == questions[plan["question_id"]]["claim"]
                  for p in candidate_eval.fact_audit.get("pending_knowledge", []))):
            review.update(accepted=True, verified_question=plan["question_id"], decision="选定的知情疑点已经核验")
        elif (not rubric.fact_barriers(candidate_eval) and not review["selected_ids"]
              and not review["introduced_severe_ids"] and not review["severity_escalations"]
              and not review["uncertain_ids"] and not review["new_minor_count"]):
            review.update(accepted=True, decision="已核验原有知情疑点的消除依据")
    if editorial_goal:
        decide(review, editorial_goal, shared=shared)
    disputed = [v for v in review.get("fact_checks", []) if not v["verified"]]
    if disputed:
        review["uncertain_ids"].extend("fact-" + v["id"] for v in disputed)
        review.update(accepted=False, decision="条款改判缺少行为变化依据，保留原稿待核")
    if shared:
        # Preserve Q. Never let the verifier manufacture votes, bypass the gate or alter the budget.
        for key in ("adjudication", "comparisons", "repair_accepted", "editorial_review"):
            if not editorial_goal or key not in ("repair_accepted", "editorial_review"):
                review.pop(key, None)
        measure(previous_story, candidate_story, previous_eval, candidate_eval, review, ask,
                quality_budget, premise, character_specs, followup_budget=review_budget)
        return review
    _anchor_revision_scores(previous_story, candidate_story, previous_eval, candidate_eval, review)
    if review_budget is not None:
        try:
            check_credit(previous_story,candidate_story,previous_eval,candidate_eval,ask,review_budget)
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            review["credit_error"]=type(exc).__name__
    return review


def _anchor_revision_scores(previous_story, candidate_story, previous_eval, candidate_eval, review):
    """Credit gains in repaired dimensions; other gains require verified comparative evidence."""
    from .review_protocol import validate_refs
    changed = changed_ids(previous_story,candidate_story)
    resolved = set(review['resolved_ids'])
    supported = {i.dimension for i in previous_eval.actionable_issues() if i.issue_id in resolved}
    if any(req.get('status') == 'violated' and req.get('issue_id') in resolved
           for req in previous_eval.fact_audit.get('requirements', [])):
        supported.add('premise_adherence')
    from .active_revision import assign_impact
    credits = review["credited_impacts"] = []
    for item in review.get('dimension_impacts', []):
        dim = item.get('dimension')
        if (dim not in candidate_eval.dimensions or dim in supported or dim not in previous_eval.dimensions
                or candidate_eval.dimensions[dim].score <= previous_eval.dimensions[dim].score
                or not str(item.get('reason') or '').strip()):
            continue
        try:
            old = validate_refs(item.get('previous_refs'), previous_story)
            new = validate_refs(item.get('candidate_refs'), candidate_story)
        except (ValueError, TypeError):
            continue
        pair = dict(dimension=dim, previous_refs=old, candidate_refs=new)
        if assign_impact(previous_story, candidate_story, pair, changed, credits):
            supported.add(dim)
    for key, dim in candidate_eval.dimensions.items():
        prior = previous_eval.dimensions.get(key)
        if prior and dim.score > prior.score and (not changed or key not in supported):
            candidate_eval.score_adjustments.append(dict(dimension=key, raw_score=dim.score,
                score=prior.score, reason='本维度缺少核验通过的修复或改动影响证据'))
            dim.score = prior.score
    apply_evidence_caps(candidate_eval)


def _validate_revision_review(data, previous_story, candidate_story, previous_eval, candidate_eval, *, specialized_causality=True):
    from .review_protocol import validate_refs, normalize_protocol_issue
    if not isinstance(data,dict):
        raise ValueError('修订核验必须为对象')
    for key in ("comparison", "comparison_skipped", "retry_inside_budget", "credited_impacts"):
        data.pop(key, None)
    old={i.issue_id:i for i in previous_eval.actionable_issues()}
    current={i.issue_id:i for i in candidate_eval.actionable_issues()}
    for key,expected in [('targets',old),('candidate_issues',current)]:
        values=data.get(key)
        if not isinstance(values,list) or len(values)!=len(expected) or {v.get('issue_id') for v in values}!=set(expected):
            raise ValueError(f'{key}必须完整且唯一覆盖输入问题ID')
    origins = {row['issue_id']: row.get('origin') for row in data['candidate_issues']}
    changed = changed_ids(previous_story, candidate_story)
    for target in data['targets']:
        target.pop("separate_risks", None)
        target["raw_status"]=target.get("status")
        if target.get('status') not in {'resolved','unresolved','uncertain'}:
            raise ValueError('目标修复状态非法')
        target['candidate_evidence_refs']=validate_refs(target.get('candidate_evidence_refs'),candidate_story)
        linked=target.get('candidate_issue_ids',[])
        if not isinstance(linked,list) or any(i not in current for i in linked):
            raise ValueError('旧问题对应的候选issue ID无效')
        if target['status']=='resolved' and linked:
            raise ValueError('已解决目标不能同时关联未解决候选问题')
        if len(linked) != len(set(linked)):
            raise ValueError('同一目标不能重复关联候选问题')
        if any(origins[cid] != 'pre_existing' for cid in linked):
            raise ValueError('未解决旧目标对应的候选问题必须标记为pre_existing')
        if not str(target.get('reason','')).strip():
            raise ValueError('修复核验缺少原因')
        length = previous_eval.fact_audit.get("character_check", {})
        if target["issue_id"] == length.get("issue_id"):
            if candidate_eval.fact_audit.get("character_check", {}).get("in_range"):
                target.update(status="resolved", candidate_issue_ids=[], reason="逐段计数已满足篇幅要求")
            else:
                target.update(status="unresolved", reason="逐段计数仍未满足篇幅要求")
                current_length = candidate_eval.fact_audit.get("character_check", {}).get("issue_id")
                if current_length in current:
                    target["candidate_issue_ids"] = [current_length]
                    origins[current_length] = "pre_existing"
                    for row in data["candidate_issues"]:
                        if row["issue_id"] == current_length:
                            row.update(origin="pre_existing", previous_evidence_refs=old[target["issue_id"]].evidence_refs)
        # A repair claim may not override a failing or absent candidate audit.
        for req in previous_eval.fact_audit.get('requirements', []):
            if target['status'] != 'resolved' or not linked_requirement(req, target['issue_id']):
                continue
            if pending_requirements([req["requirement"]], candidate_eval.fact_audit.get("requirements", [])):
                separate = separate_old_defect(req, target, data, previous_eval, candidate_eval, changed)
                if separate:
                    target.setdefault("separate_risks", []).append(separate)
                    target["reason"] += (
                        "。已确认对应硬要求修复，综合检查仍有另一项旧问题 "
                        + separate["old_unresolved_id"] + "，继续保留该问题，暂不放行。"
                    )
                    continue
                target["raw_status"] = "resolved"
                target["status"] = "uncertain"
                target["disputed_requirement"] = req["requirement"]
                target["reason"] += "；候选事实核查未证实对应要求已满足。" 
                continue
            if not specialized_causality or not req.get("causal_test"):
                continue
            cue = terminal_cue(req['requirement'])
            if not cue:
                continue
            last = last_mention(candidate_story,cue)
            current_req = next((r for r in candidate_eval.fact_audit.get('requirements', [])
                                if r['requirement'].strip('。； ') == req['requirement'].strip('。； ')), {})
            if current_req.get('status') != 'satisfied' or not last or not any(
                    r['segment_id'] == last['segment_id'] for r in target['candidate_evidence_refs']):
                target['status'] = 'uncertain'
                target['reason'] += '；候选核查或末次事件引文未共同证实该因果要求，修复未获确认。'
    for row in data['candidate_issues']:
        if row.get('origin') not in {'introduced','pre_existing','uncertain'}:
            raise ValueError('候选问题来源非法')
        row['candidate_evidence_refs']=validate_refs(row.get('candidate_evidence_refs'),candidate_story)
        row['previous_evidence_refs']=validate_refs(row.get('previous_evidence_refs',[]),previous_story,
                                                   required=row['origin']=='pre_existing')
        if not str(row.get('reason','')).strip():
            raise ValueError('问题来源缺少原因')
    extra=data.get('additional_regressions')
    impacts = data.get('dimension_impacts', [])
    if not isinstance(impacts, list) or any(not isinstance(item, dict) for item in impacts):
        raise ValueError('dimension_impacts须为对象数组')
    if not isinstance(extra,list):
        raise ValueError('缺少新增退化检查列表')
    lengths = candidate_eval.fact_audit.get("character_check",{})
    if lengths.get("in_range"):
        data["contradicted_length_claims"] = [
            i for i in extra if contradicts_count(i,lengths["minimum"],lengths["maximum"])]
        extra = [i for i in extra if i not in data["contradicted_length_claims"]]
    data['additional_regressions']=[normalize_protocol_issue(i,candidate_story) for i in extra]
    extra_ids = [i['issue_id'] for i in data['additional_regressions']]
    if len(extra_ids) != len(set(extra_ids)) or set(extra_ids).intersection(current):
        raise ValueError('新增退化必须使用独立且唯一的问题ID')
    data['valid']=True
    return data


def reconcile_revision_review(candidate_eval, previous_eval, candidate_story, review):
    """Carry unresolved goals into the current ledger instead of silently losing them."""
    from .review_protocol import normalize_protocol_issue
    previous={i.issue_id:i for i in previous_eval.actionable_issues()}
    current={i.issue_id:i for i in candidate_eval.actionable_issues()}
    resolved=[]
    escalations = []
    severity_rank = {'minor': 0, 'major': 1, 'critical': 2}
    for check in review['targets']:
        old=previous[check['issue_id']]
        if check['status']=='resolved':
            resolved.append(old)
            continue
        linked=check.get('candidate_issue_ids',[])
        if linked:
            for candidate_id in linked:
                severity = current[candidate_id].severity
                if severity_rank[severity] > severity_rank[old.severity]:
                    escalations.append({'old_id': old.issue_id, 'candidate_id': candidate_id,
                                        'from': old.severity, 'to': severity})
            # Explicit lineage lives in targets.candidate_issue_ids. Do not rename fresh
            # IDs: another fresh diagnosis may already own the old label (e.g. C01).
            continue
        raw=old.as_dict()
        used = {i.issue_id for i in candidate_eval.issues}
        while raw['issue_id'] in used:
            raw['issue_id'] = 'carry-' + raw['issue_id']
        raw.update(evidence_refs=check['candidate_evidence_refs'],scope='global',
                   action='原目标尚未确认解决：'+(old.acceptance_check or old.action),
                   edit={'operation':'structural','target_ids':[],'instruction':check['reason']},
                   replacement='')
        carried=_normalize_issue(normalize_protocol_issue(raw,candidate_story))
        candidate_eval.issues.append(carried)
    for raw in review['additional_regressions']:
        if not any(i.issue_id==raw['issue_id'] for i in candidate_eval.issues):
            candidate_eval.issues.append(_normalize_issue(raw))
    severe_new=[]
    new_minor=0
    uncertain=[]
    for check in review['candidate_issues']:
        issue=current[check['issue_id']]
        if check['origin']=='introduced':
            if issue.severity in {'major','critical'}: severe_new.append(check['issue_id'])
            else: new_minor+=1
        if check['origin']=='uncertain' and issue.severity in {'major','critical'}:
            uncertain.append(check['issue_id'])
    for issue in review['additional_regressions']:
        if issue['status']=='confirmed' and issue['issue_class']!='text_only':
            if issue['severity'] in {'major','critical'}: severe_new.append(issue['issue_id'])
            else:new_minor+=1
    uncertain += [c['issue_id'] for c in review['targets'] if c['status']=='uncertain']
    for row in review["candidate_issues"]:
        if row.get("same_risk_confirmed") is False:
            v=review.get("origin_recheck",{}).get(row["issue_id"],{})
            if v.get("origin")=="introduced":
                severe_new.append(row["issue_id"])
            else:
                uncertain.append(row["issue_id"])
    progress=any(i.severity in {'major','critical'} for i in resolved) or len(resolved)>new_minor
    selected=set(review.get("selected_ids",[]))
    if selected and not selected.intersection(i.issue_id for i in resolved):
        progress=False
    accepted=bool(progress and not severe_new and not uncertain and not escalations)
    review.update(accepted=accepted,resolved_ids=[i.issue_id for i in resolved],
                  introduced_severe_ids=severe_new,uncertain_ids=uncertain,
                  severity_escalations=escalations, new_minor_count=new_minor,
                  decision=('已有问题严重度升级' if escalations else '确认新增严重退化' if severe_new else '修订核验存在不确定项' if uncertain
                            else '目标修复已核验，未新增严重退化' if accepted else '未确认目标净修复'))
    apply_evidence_caps(candidate_eval)


_DIMENSION_ALIASES = {
    # premise_adherence
    "premise_adherence": "premise_adherence",
    "premise_requirements": "premise_adherence",
    "premise_requirement": "premise_adherence",
    "premise_following": "premise_adherence",
    "premise": "premise_adherence",
    "前提": "premise_adherence",
    "前提遵循": "premise_adherence",
    "前提遵守": "premise_adherence",
    "前提满足": "premise_adherence",
    # character_consistency
    "character_consistency": "character_consistency",
    "character": "character_consistency",
    "characterization": "character_consistency",
    "角色一致": "character_consistency",
    "角色一致性": "character_consistency",
    # dialogue_quality
    "dialogue_quality": "dialogue_quality",
    "dialogue": "dialogue_quality",
    "dialog": "dialogue_quality",
    "对白": "dialogue_quality",
    "对话": "dialogue_quality",
    "对白质量": "dialogue_quality",
    # plot_structure
    "plot_structure": "plot_structure",
    "plot": "plot_structure",
    "structure": "plot_structure",
    "情节": "plot_structure",
    "结构": "plot_structure",
    "情节结构": "plot_structure",
    # logic_coherence
    "logic_coherence": "logic_coherence",
    "logic": "logic_coherence",
    "coherence": "logic_coherence",
    "逻辑": "logic_coherence",
    "逻辑连贯": "logic_coherence",
    "逻辑连贯性": "logic_coherence",
    "逻辑一致性": "logic_coherence",
    "前后逻辑": "logic_coherence",
    "因果": "logic_coherence",
    "因果一致": "logic_coherence",
    "因果一致性": "logic_coherence",
    "因果连贯": "logic_coherence",
    # prose_quality
    "prose_quality": "prose_quality",
    "prose": "prose_quality",
    "language": "prose_quality",
    "文笔": "prose_quality",
    "语言": "prose_quality",
    "语言质量": "prose_quality",
    # creativity
    "creativity": "creativity",
    "creative": "creativity",
    "创意": "creativity",
    "创意性": "creativity",
}


def _normalize_dimension_key(raw_key: Any) -> Optional[str]:
    """把模型可能输出的维度名归一化到标准 key，返回 None 表示无法识别。

    模型输出的维度名会漂移（premise / premise adherence / 前提 / premise_requirements
    都指同一维度），若不归一化，精确匹配（如 _accept_revision 的
    ``issue.dimension == "premise_adherence"``）会漏判，dimensions 里也会因 key
    漂移而静默取不到分、把总分无端拉低。
    """
    key = str(raw_key).strip().lower().replace(" ", "_").replace("-", "_")
    return _DIMENSION_ALIASES.get(key)


def _extract_segment_ids_from_text(text: str) -> List[int]:
    """从 issue 的 action/evidence 正文提取片段编号，纠正 segment_ids 字段与正文的错位。

    evaluator 偶发 segment_ids 字段与正文片段编号不一致（如字段 [16] 但正文写"片段26"），
    导致 detail 阶段的 preserve 按错误编号找段、反馈落空。这里以正文编号合并纠正。
    """
    ids: List[int] = []
    for m in re.finditer(r"片段\s*(\d+)|第\s*(\d+)\s*段|\[(\d+)\]", text):
        num = m.group(1) or m.group(2) or m.group(3)
        try:
            sid = int(num)
        except (TypeError, ValueError):
            continue
        if sid > 0 and sid not in ids:
            ids.append(sid)
    return ids


def _normalize_issue_class(raw: Any) -> str:
    """归一化 issue_class 到 audio_critical / story_critical / text_only。"""
    s = str(raw).lower().strip().replace("-", "_").replace(" ", "_")
    if s.startswith("audio") or s.startswith("tts") or s.startswith("speaker") or s.startswith("prosody"):
        return "audio_critical"
    if s.startswith("text"):
        return "text_only"
    if s.startswith("story"):
        return "story_critical"
    return "audio_critical"  # 未识别默认 audio_critical（不丢问题）


def _normalize_issue(raw: Any, fallback_dimension: str = "overall") -> Optional[EvaluationIssue]:
    if not isinstance(raw, dict):
        return None
    valid_severities = {"critical", "major", "minor"}
    valid_scopes = {"global", "scene", "segment"}

    severity = str(raw.get("severity", "major")).lower()
    if severity not in valid_severities:
        severity = "major"

    scope = str(raw.get("scope", "global")).lower()
    if scope not in valid_scopes:
        scope = "global"

    raw_ids = raw.get("segment_ids", [])
    if not isinstance(raw_ids, list):
        raw_ids = [raw_ids]
    segment_ids = []
    for value in raw_ids:
        try:
            segment_id = int(value)
        except (TypeError, ValueError):
            continue
        if segment_id > 0 and segment_id not in segment_ids:
            segment_ids.append(segment_id)

    # 合并正文(evidence+action)提到的片段编号，纠正字段与正文的错位
    if not raw.get('evidence_refs'):
        for sid in _extract_segment_ids_from_text(
            str(raw.get("evidence", "")) + " " + str(raw.get("action", ""))
        ):
            if sid not in segment_ids:
                segment_ids.append(sid)

    impact = str(raw.get("impact", "high")).lower().strip()
    if impact not in {"high", "medium", "low", "preference"}:
        impact = "high"

    issue_class = _normalize_issue_class(raw.get("issue_class", "audio_critical"))

    replacement = str(raw.get("replacement") or raw.get("rewrite") or "").strip()

    return EvaluationIssue(
        severity=severity,
        scope=scope,
        dimension=_normalize_dimension_key(raw.get("dimension")) or fallback_dimension,
        segment_ids=segment_ids,
        evidence=str(raw.get("evidence", "")).strip(),
        action=str(raw.get("action", "")).strip(),
        impact=impact,
        issue_class=issue_class,
        replacement=replacement,
        issue_id=str(raw.get('issue_id','')),
        status=str(raw.get('status','confirmed')),
        evidence_refs=raw.get('evidence_refs',[]),
        edit=raw.get('edit',{}),
        edit_segment_ids=raw.get('edit_segment_ids',[]),
        acceptance_check=str(raw.get('acceptance_check','')),
        audio_blocking=raw.get('audio_blocking') is True,
    )


def _issues_to_prompt_delta(
    issues: List[EvaluationIssue],
    strengths: List[str],
) -> str:
    if not issues:
        return ""
    lines = ["【本轮问题】"]
    for index, issue in enumerate(issues, 1):
        location = f"片段 {issue.segment_ids}" if issue.segment_ids else "全局"
        line = (
            f"{index}. [{issue.severity}/{issue.dimension}/{location}] "
            f"{issue.evidence} 修改：{issue.action}"
        )
        if issue.replacement:
            line += f"\n   参考改写（不得破坏事实或将动作塞入对白）：{issue.replacement}"
        if issue.edit:
            line += f"\n   编辑操作：{json.dumps(issue.edit,ensure_ascii=False)}"
        if issue.acceptance_check:
            line += f"\n   验收条件：{issue.acceptance_check}"
        lines.append(line)
    if strengths:
        lines.append("【保持优点】" + "；".join(strengths))
    return "\n".join(lines)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _parse_evaluation(
    data: Dict[str, Any],
    pass_threshold: float,
    weights: Dict[str, float],
) -> Evaluation:
    dims = {}
    dimensions_data = data.get("dimensions", {})
    if not isinstance(dimensions_data, dict):
        dimensions_data = {}
    # 归一化维度 key，避免 key 漂移（如 "premise adherence"/"premise"）导致
    # 漏维度被静默填 0.0、把总分无端拉低。
    normalized_data: Dict[str, Any] = {}
    for raw_key, value in dimensions_data.items():
        norm = raw_key if raw_key in weights else _normalize_dimension_key(raw_key)
        if norm is not None:
            normalized_data[norm] = value
    missing = set(weights) - set(normalized_data)
    if missing:
        raise ValueError(f"评估缺失维度: {sorted(missing)}")
    missing_dims: List[str] = []
    for key in weights:
        d = normalized_data.get(key, 0.0)
        if isinstance(d, dict):
            raw_score = d["score"]
            if isinstance(raw_score, str) and raw_score.strip().upper() == "N/A":
                raise ValueError(f"{key}: score 不可为 N/A")
            else:
                score = float(raw_score)
            comment = str(d.get("comment", ""))
            tts_notes = str(d.get("tts_notes", ""))
        elif isinstance(d, (int, float)):
            score = float(d)
            comment = ""
            tts_notes = ""
        else:
            raise ValueError(f"{key}: score 必须是数值")
        if not math.isfinite(score) or not 0 <= score <= 5:
            raise ValueError(f"{key}: score 必须为 0~5 有限数值")
        dims[key] = DimensionScore(score=score, comment=comment, tts_notes=tts_notes)
        if key not in normalized_data:
            missing_dims.append(key)

    critical = data.get("critical_issues", [])
    if isinstance(critical, list):
        critical = [str(x) for x in critical]
    else:
        critical = []

    strengths = data.get("strengths", [])
    if isinstance(strengths, list):
        strengths = [str(x) for x in strengths]
    else:
        strengths = []

    raw_issues = data.get("issues", [])
    if not isinstance(raw_issues, list):
        raise ValueError("issues 必须为数组")
    for issue in raw_issues:
        if not isinstance(issue, dict) or issue.get("severity") not in {"critical", "major", "minor"}:
            raise ValueError("issue severity 非法")
    issues = [issue for raw in raw_issues if (issue := _normalize_issue(raw)) is not None]

    prompt_delta = str(data.get("prompt_delta", "")).strip()
    if not issues and critical:
        issues = [
            EvaluationIssue(
                severity="critical",
                scope="global",
                dimension="overall",
                segment_ids=[],
                evidence=text,
                action=prompt_delta or "修复该问题，并保持未涉及内容不变。",
            )
            for text in critical[:4]
        ]

    # 前提硬要求逐项核对：satisfied=false 的项强制转 major/critical premise issue
    premise_reqs = data.get("premise_requirements", [])
    if isinstance(premise_reqs, list):
        for req in premise_reqs:
            if not isinstance(req, dict):
                continue
            satisfied = req.get("satisfied", True)
            if isinstance(satisfied, str):
                satisfied = satisfied.strip().lower() in {"true", "1", "yes", "satisfied", "满足"}
            if satisfied:
                continue
            has_major = any(
                i.dimension == "premise_adherence" and i.severity in {"critical", "major"}
                for i in issues
            )
            if not has_major:
                requirement = str(req.get("requirement", "前提硬性要求")).strip()
                evidence = str(req.get("evidence", "")).strip()
                issues.append(EvaluationIssue(
                    severity="major",
                    scope="global",
                    dimension="premise_adherence",
                    segment_ids=[],
                    evidence=evidence or f"前提硬性要求未满足：{requirement}",
                    action=f"补齐前提硬性要求「{requirement}」，并保持未涉及内容不变。",
                ))

    severity_order = {"critical": 0, "major": 1, "minor": 2}
    issues.sort(key=lambda issue: severity_order[issue.severity])
    if not prompt_delta:
        prompt_delta = _issues_to_prompt_delta(issues, strengths)

    weighted = sum(dims[k].score * weights[k] for k in weights)
    overall = weighted
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    if missing_dims:
        print(f"[Evaluator] 警告：模型漏掉了维度 {missing_dims}，总分可能失真")

    invariants = _parse_invariants(data)

    return Evaluation(
        overall_score=overall if weights == rubric.WEIGHTS else round(overall, 2),
        pass_threshold=pass_threshold,
        dimensions=dims,
        critical_issues=critical,
        strengths=strengths,
        prompt_delta=prompt_delta,
        issues=issues,
        invariants=invariants,
        stop_recommended=_parse_bool(data.get("stop_recommended", False)),
        confidence=confidence,
        missing_dims=missing_dims,
    )


def _parse_invariants(data: Dict[str, Any]) -> List[StoryInvariant]:
    """解析 evaluator 输出的 story invariants(约束层)。"""
    raw_list = data.get("invariants", [])
    if not isinstance(raw_list, list):
        return []
    out: List[StoryInvariant] = []
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        constraint = str(raw.get("constraint", "")).strip()
        if not constraint:
            continue
        scope = raw.get("scope", [])
        if not isinstance(scope, list):
            scope = []
        out.append(StoryInvariant(
            id=str(raw.get("id", f"I{len(out) + 1}")).strip(),
            constraint=constraint,
            type=str(raw.get("type", "")).strip(),
            scope=[str(x) for x in scope],
            severity=str(raw.get("severity", "critical")).strip() or "critical",
            checkable=bool(raw.get("checkable", True)),
        ))
    return out
