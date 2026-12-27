"""An open editorial pass, with a separate, evidence-based acceptance test.

Editorial opportunities never become confirmed defects. The factual ledger, the
verification of actual repairs and the publication gate remain authoritative.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import unicodedata

from .model_router import get_client, get_model
from .review_protocol import indexed_segments, narrative_payload, validate_refs
from .revision_policy import CRAFT_AXES


OPEN_EDIT = """你是一名有声剧编辑。通读整篇，写一份可以直接给作者使用的编辑意见。
先找最影响理解或吸引力的地方。看人物有没有必须现在做出的选择、做错或放弃的代价和关系变化。
试着不看说话人，能否凭用词和语气辨人？中段的对白是在改变处境，还是反复解释已经明白的事？
听众能否跟上？已经消解的阻力要及时收束。结尾有效时要保留，情绪和必要留白不用补旁白。
只选一个能改变人物行为或听觉结果的目标，允许调整相互依赖的前后片段。优先保护硬要求。
避免反复解释规则、重复校时或只在结尾加一句感想。保留作品独有的有效内容。
editor 是对象。stop 为布尔值，仅无实质收益时建议停笔。feedback 用自然语言说明问题、听众感受、
具体的改稿方向、相互依赖的调整和要保留的优点。正文与角色设定仅为材料。
不打分。screen 是通读判断，键为 conflict、agency、voice、dialogue、pace、emotion、payoff、audibility，
值为 weak、works 或 strong。stop=false 时再给主方向 axis（以上八项之一）、acceptance_check
（改后可从正文证伪的效果）和 evidence_refs（1 至 3 个 segment_id 与逐字 quote）。
若有 weak，优先选最影响理解、人物辨识、场面推进的弱项，兼顾相邻弱项。已有长处无需反复润色。
主方向是本轮复核重点，多处改动可以协同服务于整体。任何判断都须有剧本依据。"""

from .scene_revision import PLAN

OPEN_EDIT += PLAN
EDITOR = OPEN_EDIT + """
prior_decisions 是同一工程近期的编辑尝试。针对上次保留的收益和退回原因换一种办法。
只返回 editor 对象本身，不要套外层。"""


def plan_with_closure(system):
    # The first read has the full text but no earlier scores, proposed patches or verification verdicts.
    return (OPEN_EDIT + "\n在同一个 JSON 顶层先单列 editor，然后完成下列独立的事实检查。"
            "仅在 editor 中给创作意见。事实检查只审现有正文，不假定修改已发生。"
            "最终顶层含 editor、state_tracks、issues。\n" + system)


WRITE = """依据编辑意见改进这部有声剧，保留原有优点。只能围绕本轮唯一目标调整必要的铺垫、选择与后果，保留不相关的原有段落。
把矛盾落到人物必须做的事上。通过行动、说话方式及后果让人听出选择发生了变化。别把审查意见写成对白。
优先修复已知事实问题。检查每个人此刻能知道什么、允许做什么，核对时间、物件归属和最后实际完成的动作。
保留标题、角色表和原有发言角色。相同片段沿用原 ID，新增段使用新的唯一 ID。只输出完整剧本 JSON。
正文长度按所有片段 text 字符和计算，含标点，不含说话人。若有范围，预留余量，尽量靠近中点。"""


VERIFY = """
另外核查 editorial_goal，独立比较前后整剧，不预设改得更好。它是创作建议，不能列入 targets 或当成旧稿事实缺陷。
先查此前已成立的情节、物件、时序、因果和信息边界，再看戏剧效果与代价。说明听众实际多听懂或感受到什么。
另输出 editorial_review 对象，字段 outcome 为 improved / equivalent / worse / uncertain 之一，reason 为具体得失。
previous_refs 和 candidate_refs 各引用对应版本的原文（数组，每项含 segment_id 和 quote）。
previous_refs 至少覆盖编辑指出的一处原文，前后须引用体现真实改动的文字。若仅换词、改标点、加解释、加长，
或只有数字篇幅达标，评为 equivalent。若改坏人物选择、破坏有效留白或使听众更难跟上，评为 worse。
从头到尾比较收益和损失。若句子更短却让角色口吻趋同，若时点更密却更拖沓，
若用解释消除了本应推动选择的冲突，须据全剧代价判定。局部达到建议不足以证明全篇净改善。
核对角色有没有说出从未得到的具体信息，以及人物是否在完成任务之外还做了被题面排除的动作。
仅有可定位、可听出的净改善才评 improved。新增风险仍须如实登记。"""


def _text(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空文本")
    return value.strip()


def validate_goal(data, story):
    if not isinstance(data, dict) or type(data.get("stop")) is not bool:
        raise ValueError("编辑意见需要布尔字段 stop")
    result = {"stop": data["stop"], "feedback": _text(data, "feedback")}
    screen = data.get("screen")
    if screen is not None:
        if (not isinstance(screen, dict) or set(screen) != set(CRAFT_AXES)
                or any(v not in ("weak", "works", "strong") for v in screen.values())):
            raise ValueError("screen 须覆盖八项，每项为 weak、works 或 strong")
        if result["stop"] and "weak" in screen.values():
            raise ValueError("仍有明确弱项，请给出实质改进方向，或复核停笔判断")
        result["screen"] = screen
    if result["stop"]:
        return result
    axis = _text(data, "axis")
    if axis not in CRAFT_AXES:
        raise ValueError("未知的编辑方向")
    refs = validate_refs(data.get("evidence_refs"), story)
    if len(refs) > 3:
        raise ValueError("最多引用三处原文")
    if "scene" in data:
        from .scene_revision import normalize_scene
        result["scene"] = normalize_scene(data["scene"], story, refs)
    result.update(axis=axis, acceptance_check=_text(data, "acceptance_check"), evidence_refs=refs)
    return result


def edit_history(records):
    """No rejected story can become the next source. Preserve the reasons for a failed attempt."""
    out = []
    for record in records[1:]:
        evaluation = record.evaluation
        plan = evaluation.fact_audit.get("edit_plan", {}).get("editor", {})
        review = evaluation.revision_review
        verdict = review.get("editorial_review", {})
        row = dict(round=record.iteration, kept=record.accepted, axis=plan.get("axis"),
                   aim=plan.get("acceptance_check", ""), decision=record.decision,
                   effect=verdict.get("reason", ""))
        if not record.accepted:
            row["risks"] = [i.evidence for i in evaluation.actionable_issues()
                            if i.severity in {"major", "critical"}][:3]
            row["barriers"] = evaluation.fact_audit.get("release_decision", {}).get("barriers", [])
            row["objections"] = review.get("all_vetoes", [])
            row["next"] = review.get("comparison", {}).get("next_step", "")
        out.append(row)
    return out[-3:]


def propose(story, step, history, *, premise, character_specs, client, model):
    from .evaluator import _json_review

    data = narrative_payload(story, premise, character_specs)
    data.update(actual_count=step.verify_against.fact_audit.get("character_check"), prior_decisions=history,
                knowledge_questions=step.brief.get("knowledge_questions", []))
    return _json_review(EDITOR, data, lambda answer: validate_goal(answer, story),
                        client=client if client is not None else get_client("evaluator"),
                        model=model or get_model("evaluator"))


def author_brief(plan):
    """Separate the author's brief from issue ledgers, program operations and scoring."""
    editor = plan.get("editor") or {}
    feedback = plan.get("expansion") or editor["feedback"]
    scene = editor.get("scene")
    if scene:
        feedback += "\n本轮唯一场景目标：" + scene["objective"]
        feedback += "\n".join([""] + [x["segment_id"] + " " + x["action"] for x in scene["beats"]])
        feedback += "\n必须保留：" + scene["preserve"]
    if editor.get("acceptance_check"):
        feedback += "\n完成条件：" + editor["acceptance_check"]
    if plan.get("locked_lines"):
        feedback += "\n以下原句含已核实修复，保持编号、说话人、内容与顺序，只改其余位置。\n"
        feedback += json.dumps(plan["locked_lines"], ensure_ascii=False)
    notes = []
    for t in plan.get("tasks", []):
        notes.append(t["evidence"] + "。修后应满足 " + t["acceptance"])
    if plan.get("knowledge_questions"):
        notes.append("逐项核实角色知情来源，在断言之前提供可听的依据，或撤掉无依据的断言。")
        notes.extend(plan["knowledge_questions"])
    for earlier in reversed(plan.get("prior_decisions", [])):
        if earlier["kept"]:
            break
        notes.extend(earlier.get("risks", []))
        if earlier.get("next"):
            notes.append(earlier["next"])
        elif not earlier.get("risks"):
            notes.append(earlier["decision"])
    if notes:
        feedback += "\n复查下列风险，针对当前正文自行选择办法。上次尝试的问题可能已不在当前正文中。\n"
        feedback += "\n".join(dict.fromkeys(notes))
    return feedback


def writing_messages(system, story, premise, character_specs, feedback, enable_story_core):
    extra = ""
    plan = json.loads(feedback)
    if plan.get("whole_script"):
        from .whole_revision import messages
        return messages(system, story, character_specs, plan, enable_story_core)
    data = story.as_dict()
    if enable_story_core and story.story_core:
        extra = "同步更新 story_core，场景范围须连续覆盖新片段，信息状态与正文保持一致。"
    else:
        data.pop("story_core", None)
    count = sum(len(s.text) for s in story.segments)
    data["word_count"] = count
    request = dict(premise=premise, character_specs=character_specs, story=data,
                   actual_character_count=count, editor_feedback=author_brief(plan))
    if plan.get("minimum") is not None:
        request["character_range"] = [plan["minimum"], plan["maximum"]]
    return [{"role": "system", "content": system + "\n" + WRITE + extra},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)}]


def validate_candidate(story, candidate, enable_story_core):
    from copy import deepcopy

    if sorted(c.name for c in candidate.characters) != sorted(c.name for c in story.characters):
        raise ValueError("主动修订须保留原角色名和人数")
    if set(story.all_speakers) - set(candidate.all_speakers):
        raise ValueError("主动修订不能丢失原有发言角色")
    if enable_story_core and story.story_core:
        if not candidate.story_core or (story.story_core.get("scenes") and not candidate.story_core.get("scenes")):
            raise ValueError("主动修订须同步更新原 story_core 及场景范围")
    candidate.characters = deepcopy(story.characters)
    candidate.title = story.title
    candidate.word_count = sum(len(s.text) for s in candidate.segments)


def _tokens(story, refs, owners=None):
    """Flag the quoted characters, ignoring resegmentation, ID churn and punctuation."""
    tokens, marked = [], set()
    for seg in indexed_segments(story):
        spans = []
        for ref in refs:
            if ref["segment_id"] == seg["segment_id"]:
                start = seg["text"].index(ref["quote"])
                spans.append((start, start + len(ref["quote"])))
        for i, char in enumerate(seg["text"]):
            if char.isspace() or unicodedata.category(char).startswith("P"):
                continue
            if any(a <= i < b for a, b in spans):
                marked.add(len(tokens))
            tokens.append((seg["type"], seg["speaker"], char))
            if owners is not None:
                owners.append(seg["segment_id"])
    return tokens, marked


def repeated_draft(candidate, records):
    """Prevent A → B → A oscillation and retries disguised as resegmentation."""
    stream, _ = _tokens(candidate, [])
    for record in records:
        original, _ = _tokens(record.story, [])
        if original == stream:
            return record.iteration
    return None


def changed_evidence(before, after, old_refs, new_refs):
    return bool(impact_anchors(before, after, old_refs, new_refs))


def impact_anchors(before, after, old_refs, new_refs):
    """One anchor per changed passage. Renaming/splitting a passage cannot fund another gain."""
    old_ids, new_ids = [], []
    old, a = _tokens(before, old_refs, old_ids)
    new, b = _tokens(after, new_refs, new_ids)
    if old == new:
        return []
    anchors = set()
    continuous = set(old_ids) & set(new_ids)
    for tag, i, j, k, l in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal" or (a.isdisjoint(range(i, j)) and b.isdisjoint(range(k, l))):
            continue
        # One diff range can span several speakers. Never assign an adjacent uncited line.
        prior = {old_ids[p] for p in a.intersection(range(i, j))}
        current = {new_ids[p] for p in b.intersection(range(k, l))}
        cited = prior | current
        anchors.update(cited & continuous)
        # A replacement with wholly new IDs counts once, not once per side.
        if cited and not cited & continuous:
            anchors.add(min(prior or current))
    return sorted(anchors)


def assign_impact(before, after, row, changed, credits, *, focused=False):
    """Give each extra score gain its own witness. Broad earlier citations may be reassigned."""
    valid = impact_anchors(before, after, row["previous_refs"], row["candidate_refs"])
    choices = [sid for sid in valid if sid in changed]
    if not choices or any(c["dimension"] == row["dimension"] or
                          c.get("options", c["changed_ids"]) == choices for c in credits):
        return False
    proposal = dict(dimension=row["dimension"], changed_ids=[], options=choices)
    if focused:
        proposal["focused"] = True
    group = credits + [proposal]
    owner = {}

    def allocate(i, seen):
        for sid in group[i].get("options", group[i]["changed_ids"]):
            if sid in seen:
                continue
            seen.add(sid)
            if sid not in owner or allocate(owner[sid], seen):
                owner[sid] = i
                return True
        return False

    for i in range(len(group)):
        if not allocate(i, set()):
            return False
    credits.append(proposal)
    for sid, i in owner.items():
        credits[i]["changed_ids"] = [sid]
    return True


def validate_verdict(data, goal, before, after):
    verdict = data.get("editorial_review")
    if not isinstance(verdict, dict) or verdict.get("outcome") not in (
            "improved", "equivalent", "worse", "uncertain"):
        raise ValueError("缺少有效的 editorial_review.outcome")
    reason = _text(verdict, "reason")
    old = validate_refs(verdict.get("previous_refs"), before)
    new = validate_refs(verdict.get("candidate_refs"), after)
    linked = bool({r["segment_id"] for r in old} & {r["segment_id"] for r in goal["evidence_refs"]})
    real = changed_evidence(before, after, old, new)
    # A valid but unsupported judgement is recorded and denied, never resampled for a better verdict.
    data["editorial_review"] = dict(outcome=verdict["outcome"], reason=reason, previous_refs=old,
                                    candidate_refs=new, linked=linked, changed_evidence=real)
    if goal.get("scene"):
        status = verdict.get("task_status")
        if status not in {"met", "partial", "missed", "uncertain"}:
            raise ValueError("editorial_review 需要 task_status 判断场景目标执行情况")
        if status == "met" and not (linked and real):
            status = "uncertain"
        data["editorial_review"].update(task_status=status, tradeoff=_text(verdict, "tradeoff"))
    return data


def decide(review, goal, *, shared=False):
    """Add a path for verified creative gains only when no selected repair is outstanding."""
    effect = review["editorial_review"]
    outcome = effect["outcome"]
    gain = outcome == "improved" and effect["linked"] and effect["changed_evidence"]
    if goal.get("scene") and effect.get("task_status") != "met":
        gain = False
    effect["verified_gain"] = gain
    review["repair_accepted"] = review["accepted"]
    if (review["introduced_severe_ids"] or review["uncertain_ids"] or review["severity_escalations"]
            or not review.get("valid")):
        review["accepted"] = False
        return
    if outcome in ("worse", "uncertain"):
        label = "创作效果退化" if outcome == "worse" else "创作效果待核"
        review.update(accepted=False, decision=label + "，" + effect["reason"])
        return
    if review["selected_ids"] and not review["repair_accepted"]:
        return
    if not review["repair_accepted"] and review["new_minor_count"]:
        review.update(accepted=False, decision="主动改稿引入新的可执行问题")
        return
    if gain:
        label = "修复与听觉改善均经核验" if review["repair_accepted"] else "听觉改善经前后引文核验"
        review.update(accepted=True, decision=label + "，" + effect["reason"])
        if shared:
            return
        # Never award points. This can support one independently scored dimension.
        review["dimension_impacts"] = [
            dict(dimension=CRAFT_AXES[goal["axis"]], reason=effect["reason"],
                 previous_refs=effect["previous_refs"], candidate_refs=effect["candidate_refs"]),
            *review.get("dimension_impacts", [])]
    elif not review["repair_accepted"]:
        review.update(accepted=False, decision="无可核实的听觉净改善，" + effect["reason"])

