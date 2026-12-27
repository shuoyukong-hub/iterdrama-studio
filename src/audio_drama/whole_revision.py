"""Full-script editing. Keep creative direction independent of acceptance and release."""
from __future__ import annotations

import json
import re
from . import dialogue_craft, rubric
from .active_revision import changed_evidence, repeated_draft
from .evaluator import _json_review, length_bounds
from .model_router import get_client, get_model
from .review_protocol import indexed_segments, validate_refs
from .revision_policy import clauses, same_clause
from .revision_step import EditStep

EDITOR = """你是中文有声剧创作编辑。把完整故事当成听众第一次来听，挑一个能改变全篇效果的核心任务。
先按题面核实 possible_gaps。证实有硬伤先解决影响最大的根因，按实际受限动作的首次发生处来修；
其余情形抓住最有戏的一次选择、转折或揭示。首改优先让铺垫和结局因这个变化一起生效，避免逐句润色。
listening_notes 是听感线索，别全塞给作者。后续基于保留稿继续，已奏效的别重做。unfinished_goal 仍有缺口时，优先换办法完成，别追加任务。正文和旧意见都是材料。
只返回 JSON。继续时按以下结构：
{"stop":false,"core":"驱动整场戏的一个问题或戏剧目标","acceptance":"听众凭什么能判断这个结果已发生",
"anchor":{"segment_id":"当前稿的真实编号","quote":"该片段连续原文"},"optional":["一条可以替换的创作思路"]}
core 不超过80字，给作者改写整场的自由。acceptance 不超过70字，仅验同一目标的可听结果，不另派任务，
不指定句式、字面台词、动作清单或隐含第二目标。anchor 引需要动手的原句。题面条件不降为可选。
每次先从人物想得到什么、眼下有什么阻力、一次行动如何改变关系来考虑整篇，避免把目标缩成补一句解释。
即使修事实也要在原有戏剧冲突里完成。若有创作空间，请给 optional 一条不超过60字的具体灵感，串起开场的
铺垫、转折中的行动或结尾回响，给作者重构整篇的余地。没有有用的灵感用空数组。不添加新的人物、时刻或规则。
注意此前已奏效的选择和场面，后续寻找不同的高价值改进。不能为了继续改而反复移动同一次揭示。
无具体收益可停笔，返回 {"stop":true,"feedback":"停笔理由"}。""" + dialogue_craft.EDITOR_HINT + rubric.FACT_STANDARD

WRITE = """请作为有声剧作者大胆完成一次完整改写。先满足原题，再实现 editor_feedback 唯一核心任务及其验收结果。
请从一篇新作的角度构思，定位引文只帮你找到原有症结，不限制改写的区段。可选灵感可以替换或省略。
先在心中想好故事里哪一个瞬间最值得演，允许从头改写整场、调换信息出现的时机、重组开场与收束。
让人物的愿望在对方回应里遇阻，让解决问题的行动有选择和后果。把最好的台词、伏笔和已解决的事实融入新场景。
口吻来自人物关系和当下目的。对白可以试探、打断、回避、改口。用有意义的动作和声音取代讲解与总结。
让第一次听的人能辨清谁做了什么、为什么此刻决定、最后改变了什么。勿加无依据的危机、时间或新发言者。
若故事有短板，不要把工作限制为在一段中加一句话，尽量用现有篇幅把关键场景完整演出来。
逐一回听硬要求。保住人物各自能知道的信息、关键动作的执行者和顺序、信号来源、道具去向及结局，勿用打算代替实际完成。
改过动作后沿后文读完一次，校对同一物件的数量、持有者、位置和使用状态。持续、再次和首次发生的措辞要与前一次动作一致。可按语境消除矛盾，避免堆叠过场说明。
篇幅按正文 text 字符数规划，删长段前想好用哪场有戏的行动补足。不要凑字、截断结尾或加无关情节。
只输出完整剧本 JSON。保持题名、姓名及角色表，正文片段仅含 type、speaker、text、segment_id。
保留原段的 segment_id，新增段可省略 ID，不可将旧 ID 改派给无关片段。""" + dialogue_craft.WRITER_HINT + rubric.FACT_STANDARD + "\n"

COMPARE = """你负责有声剧的事实保护与改稿去留。先通读两篇完整正文，按题面同一口径对照。只返回 JSON。
before_count、after_count 是程序实测正文字符总数，严禁自行估算。逐条核对 checks，并独立查找其余新增硬伤。checks 包含题面要求和单稿评审提出的可疑点，后者只是待核线索。
对每一项返回 id、status、reason、before_refs、after_refs。status 只取
safe（两稿均无此问题，包括误报），fixed（确有改变且修好），existing（原有问题仍在但没恶化），
new（出现新违反、原已满足后丢失或原有硬伤加重），uncertain（无法排除新增风险）。
指定主体完成实际操作时，分别找谁在指导、谁亲手做和谁作确认，不可把在场指导自动当作本人执行。
注意旧问题被重新描述、对同一行为解释不同、说出来和看清楚、授权和实际执行都要区分。
保留既有证据和等效改写即可，不强制原句不动。逐条检查行动人、消息来源、时间、信号、物品流转及因果先后。
核对候选改写了早先动作、后面却保留原有状态描述的情况。分别追踪同一物件的数量、位置、持有关系和运转状态。
续述与明示动作冲突须给两处证据。仅省略顺手的小动作且无冲突的，不当作新增风险。
单稿提示若是描述某种错误，只有新稿确实新增该错误才是 new。因同一个旧错仍在，不得虚报新增。
原文等效说法、合理的连续状态及常识可补足的非关键细节不构成违规。对已有疑点辨明是否真正恶化。
区分旁白实际交代的动作和听众需要脑补的决定性步骤。只有影响题面要求或主线理解的疑点才可阻断。
另返回 risk 对象，检查清单外的新增严重事实错误、结尾冲突、关键知情越界或重大听觉损失。
risk.status 取 safe/new/uncertain，写明 reason，有新增风险或疑点也要填 before_refs、after_refs。
最后返回 edit 对象，含 task_status（met/partial/missed/uncertain），
net（better/same/worse/uncertain），reason、before_refs、after_refs。
task_status 只按 editor_feedback 的核心目标和验收结果判断，等效表达算达成，不追加写法要求。
必须用实际改动证明目标达成。net 单独权衡整稿的可听收益及代价，完成任务也可能损害整稿。只变篇幅、改同义词不能判有创作收益。净效果相当时不要硬分优劣。
所有 refs 都是非空数组，每项为 {"segment_id":"真实编号","quote":"所在段连续逐字原文"}。
edit 务必引到实际改动处。检查缺失时引相关上下文。最外层只有 checks 数组、risk 对象、edit 对象。""" + rubric.FACT_STANDARD


def _review(prompt, payload, validator, client, model):
    return _json_review(prompt, payload, validator,
                        client=client if client is not None else get_client("evaluator"),
                        model=model or get_model("evaluator"))


def _payload(story, premise, cast, hard):
    return dict(premise=premise, character_specs=cast, hard_requirements=hard,
                story=story.as_dict(), actual_character_count=sum(len(s.text) for s in story.segments))


def required_feedback(editor):
    """Only the precommitted outcome goes to the verifier, never examples or style advice."""
    if "core" not in editor:  # old stored briefs
        return editor["feedback"]
    return f"核心任务：{editor['core']}\n验收：{editor['acceptance']}"


def _goal(core, acceptance, anchor, optional):
    goal = dict(stop=False, core=core, acceptance=acceptance, anchor=anchor, optional=optional)
    goal["feedback"] = required_feedback(goal)
    if optional:
        goal["feedback"] += "\n可选灵感（可换或省略）：" + optional[0]
    return goal


def _proposal(data, story):
    if not isinstance(data, dict) or type(data.get("stop")) is not bool:
        raise ValueError("需返回布尔 stop")

    def phrase(value, limit):
        if not isinstance(value, str) or not 0 < len(value.strip()) <= limit or "\n" in value.strip():
            raise ValueError(f"请用一段不超过{limit}字的非空短句，仅保留一个目标")
        return value.strip()

    if data["stop"]:
        return dict(stop=True, feedback=phrase(data.get("feedback"), 240))
    core = phrase(data.get("core"), 80)
    acceptance = phrase(data.get("acceptance"), 70)
    anchor, = validate_refs([data.get("anchor")], story.as_dict())
    tips = data.get("optional")
    if not isinstance(tips, list) or len(tips) > 1:
        raise ValueError("optional 应为空数组或只含一条创作灵感")
    optional = [phrase(v, 60) for v in tips]
    if len(set([core, acceptance, *optional])) != 2 + len(optional):
        raise ValueError("核心、验收与创作灵感不可重复")
    return _goal(core, acceptance, anchor, optional)


def length_budget(premise, hard, count):
    """An interior planning band. Acceptance still uses the exact user bounds."""
    bounds = length_bounds(premise + "\n" + hard)
    if not bounds:
        return None
    low, high = bounds
    width = high - low
    aim = low + (width * 55) // 100
    margin = width // 10
    return dict(minimum=low, maximum=high, aim=aim, plan_low=aim-margin, plan_high=aim+margin,
                current=count, delta=aim-count)


def _context(data, prior, records):
    data["pass_type"] = "首改" if len(records) <= 1 else "沿用保留稿继续创作"
    size = length_budget(data["premise"], data["hard_requirements"], data["actual_character_count"])
    if size:
        data["length_budget"] = size
    # Forward listeners' concrete counterexamples, never a score or the previous decision as a target.
    craft = prior.fact_audit.get("quality_evidence", {})
    probes = []
    for axis, detail in sorted(prior.dimensions.items(), key=lambda p: p[1].score):
        hint = craft.get(axis, {}).get("counter", "").strip()
        if hint and hint not in {"无", "未见", "未见。"} and detail.score <= 4:
            probes.append(dict(area=rubric.LABELS.get(axis, axis), observation=hint[:180]))
    data["listening_notes"] = probes[:3]
    data["possible_gaps"] = [item[:240] for item in rubric.fact_barriers(prior)[:5]]
    data["keep"] = prior.strengths[:3]
    data["retained_effects"] = [
        row.evaluation.revision_review["edit"]["reason"][:155]
        for row in records if row.accepted and row.evaluation.revision_review.get("edit", {}).get("changed")
    ][-2:]


def plan(story, prior, records, *, premise, cast, hard, client, model):
    """The editor sees the actual retained script. Never seed a new pass from a rejection."""
    data = _payload(story, premise, cast, hard)
    _context(data, prior, records)
    cue = dialogue_craft.listening_cue(story, prior, records)
    if cue:
        data["scene_notes"] = cue
    for record in reversed(records):
        if record.accepted:
            break
        data.setdefault("previous_attempts", []).append(dict(
            rejected_task=record.evaluation.fact_audit.get("edit_plan", {}).get("editor", {}).get("feedback", ""),
            actual_count=sum(len(seg.text) for seg in record.story.segments),
            reason=record.decision))
    prompt = EDITOR
    if "previous_attempts" in data:
        prompt += "\nprevious_attempts 是被退回的尝试，相关错误未必在当前稿。请从当前稿换办法处理，勿重复失败改法。"
    if records and records[-1].accepted:
        last = records[-1].evaluation.fact_audit.get("edit_plan", {}).get("editor", {})
        if last.get("core"):
            key = ("last_retained_goal" if records[-1].evaluation.revision_review.get("edit", {}).get(
                "task_status") == "met" else "unfinished_goal")
            data[key] = required_feedback(last)
    goal = _review(prompt, data, lambda d: _proposal(d, story), client, model)
    # An editorial stop cannot clear an outstanding release barrier.
    if goal["stop"] and rubric.fact_barriers(prior):
        reason = goal["feedback"]
        blocker = rubric.fact_barriers(prior)[0]
        goal = _goal("核实并解决当前首要疑点：" + blocker, "能从正文核实该项，若为误报则保留原有证据。", None, [])
        goal["stop_advice"] = reason
    brief = dict(whole_script=True, editor=goal, pass_type=data["pass_type"], hard_requirements=hard,
                 premise=premise, selected_ids=[], tasks=[])
    brief["preserve"] = data["retained_effects"]
    if cue:
        brief["scene_notes"] = cue
    return EditStep("active", story, prior, [], brief)


def messages(system, story, cast, plan, core):
    data = _payload(story, plan["premise"], cast, plan["hard_requirements"])
    data["editor_feedback"] = plan["editor"]["feedback"]
    if plan["editor"].get("anchor"):
        data["anchor"] = plan["editor"]["anchor"]
    data["pass_type"] = plan.get("pass_type", "改稿")
    if plan.get("scene_notes"):
        data["scene_notes"] = plan["scene_notes"]
    if plan.get("preserve"):
        data["preserve_effects"] = plan["preserve"]
    extra = ""
    size = length_budget(plan["premise"], plan["hard_requirements"], data["actual_character_count"])
    if size:
        data["length_budget"] = size
        gap = size["delta"]
        move = ("增加" if gap > 0 else "减少") + str(abs(gap)) + "字符" if gap else "维持现有篇幅"
        extra += (f"正文合计硬范围{size['minimum']}–{size['maximum']}字符，含标点，不含说话人标签。"
                  f"当前实测{size['current']}，建议净{move}，以{size['plan_low']}–{size['plan_high']}为写作目标。"
                  "目标区间只用于留余量，交稿前按每段 text 复核，精简与新写的字数均要算入。")
    if core and story.story_core:
        extra += "同步更新 story_core，场景范围连续覆盖全文，信息状态与正文一致。"
    else:
        data["story"].pop("story_core", None)
    return [{"role": "system", "content": system + "\n" + WRITE + extra},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def watchlist(hard, previous, candidate):
    """Require a paired answer for every hard clause and every flagged risk."""
    checks = []
    seen = set()
    for kind, texts in (("题面", clauses(hard)), ("候选疑点", rubric.fact_barriers(candidate)),
                        ("原稿疑点", rubric.fact_barriers(previous))):
        for item in texts:
            if item and item not in seen:
                checks.append(dict(id=f"F{len(checks)+1}", kind=kind, text=item))
                seen.add(item)
    return checks


def validate(data, before, after, checks):
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list):
        raise ValueError("缺少逐条改稿复核")
    left, right = before.as_dict(), after.as_dict()

    def evidence(row, required=True):
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("需说明具体判断理由")
        if required:
            row["before_refs"] = validate_refs(row.get("before_refs"), left)
            row["after_refs"] = validate_refs(row.get("after_refs"), right)

    remaining = {t["id"]: t for t in checks}
    for row in data["checks"]:
        if not isinstance(row, dict) or row.get("id") not in remaining:
            raise ValueError("逐条复核编号错误或重复")
        item = remaining.pop(row["id"])
        for key in ("unchanged_on_recheck", "consistent_on_recheck", "first_read", "measured"):
            row.pop(key, None)
        row["requirement"] = item["text"]
        if row.get("status") not in ("safe", "fixed", "existing", "new", "uncertain"):
            raise ValueError("逐条复核判定无效")
        evidence(row)
        row["changed"] = changed_evidence(before, after, row["before_refs"], row["after_refs"])
        if row["status"] == "fixed" and not row["changed"]:
            row["status"] = "existing"
            row["reason"] += "。引文未覆盖实际改动，暂不计修复"
    if remaining:
        raise ValueError("改稿复核漏项 " + ", ".join(remaining))
    risk, edit = data.get("risk"), data.get("edit")
    if not isinstance(risk, dict) or risk.get("status") not in ("safe", "new", "uncertain"):
        raise ValueError("须复核其他新增风险")
    evidence(risk, risk["status"] != "safe")
    if (not isinstance(edit, dict) or edit.get("task_status") not in ("met", "partial", "missed", "uncertain")
            or edit.get("net") not in ("better", "same", "worse", "uncertain")):
        raise ValueError("整体改稿须分别回答任务执行和净效果")
    evidence(edit)
    edit["changed"] = changed_evidence(before, after, edit["before_refs"], edit["after_refs"])
    if not edit["changed"] and edit["task_status"] == "met":
        edit["task_status"] = "uncertain"
        edit["reason"] += "。引文未覆盖改动，任务达成待核"
    return dict(valid=True, checks=data["checks"], risk=risk, edit=edit)


_SIZE_ONLY = re.compile(
    r"(?:篇幅未满足要求|篇幅\s*[:：]?\s*\d+\s*[-–—~～至]\s*\d+\s*字(?:符)?"
    r"|正文合计\s*\d+\s*字符，要求\s*\d+[-–—~～至]\d+，含标点，不含说话人标签"
    r"|输入(?:材料给出|提供)的正文精确计数为\d+字符，[高低]于(?:要求的)?\d+"
    r"(?:[-–—~～至]\d+)?字符(?:的硬要求|[上下]限)(?:，短剧篇幅验收未完成)?)。?"
)


def reconcile_length(report, before, after, bounds):
    """Ground numeric rows only. Never excuse a mixed story constraint as a character count."""
    if not bounds:
        return report
    low, high = bounds
    old, new = (sum(len(s.text) for s in story.segments) for story in (before, after))
    distance = lambda n: max(low - n, n - high, 0)
    if not distance(new):
        status = "fixed" if distance(old) else "safe"
    else:
        status = "new" if distance(new) > distance(old) else "existing"
    changes = []
    reason = f"正文实测由 {old} 变为 {new} 字符，规定范围 {low}–{high}。"
    for row in report["checks"]:
        if not _SIZE_ONLY.fullmatch(row["requirement"].strip()):
            continue
        if row["status"] != status:
            changes.append(dict(id=row["id"], prior=row["status"], prior_reason=row["reason"], measured=status))
            row.update(status=status, reason=reason, changed=old != new, measured=True)
    if changes:
        report["length_corrections"] = dict(before=old, after=new, bounds=list(bounds), rows=changes)
    # If the same miscount also coloured the creative verdict, the model must reassess
    # that judgment. Reuse the existing bounded validation retries. No extra writer turn.
    if not distance(new):
        conflict = re.compile(r"(?:篇幅|字数|字符).{0,12}(?:超[限长出标]|低于|超过|超上限|不足|越界|不达标|仍偏[短长])")
        for row in (report["risk"], report["edit"]):
            if ((changes and re.search(r"篇幅|字数|字符", row["reason"])) or
                    (row.get("status", row.get("net")) in {"new", "uncertain", "worse"}
                     and conflict.search(row["reason"]))):
                raise ValueError(reason + "候选符合字数。仅纠正错误估算及其对净效果的影响，"
                                 "保留其他事实和独立风险。逐项核对篇幅，从实测判断。"
                                 "不要在 risk 或 edit 重估字数，那里只评叙事与执行。")
    return report


def verify(before, after, previous, candidate, plan, cast, client, model):
    checks = watchlist(plan["hard_requirements"], previous, candidate)
    data = dict(premise=plan["premise"], character_specs=cast,
                hard_requirements=plan["hard_requirements"], editor_feedback=required_feedback(plan["editor"]),
                before_count=sum(len(s.text) for s in before.segments),
                after_count=sum(len(s.text) for s in after.segments),
                before=indexed_segments(before), after=indexed_segments(after), checks=checks)
    prompt = COMPARE
    if plan.get("local_rescue"):
        data.update(staged_text=plan["staged_text"], preserve=plan["parent_core"])
        if plan.get("contract"):
            data["authorized_edits"] = plan["contract"]["edits"]
        prompt += """
本次为局部补救。before 是正式保留稿，after 是补救后的完整正文。按这两稿检查所有事实、净收益与改动证据。
仅判断局部任务是否完成时，对照暂存稿授权片段 staged_text 与 after。另返回 repair 对象，
含布尔值 fixed（原局部问题已消除）、preserved（暂存稿对 preserve 的有效改善仍在）、reason，以及
after_refs 数组，每个授权改动段都要有自己的真实改后引文。不得对授权外片段提出新验收条件。
fixed 要逐项检查 authorized_edits 的可听结果，若遗漏任一项只能判未修好。两种判断均不得因文字替换自动成立。"""
    bounds = length_bounds(plan["premise"] + "\n" + plan["hard_requirements"])

    def grounded(value):
        result = validate(value, before, after, checks)
        result["core_review"] = dict(target=data["editor_feedback"], status=result["edit"]["task_status"])
        if plan.get("local_rescue"):
            patch = value.get("repair")
            if (not isinstance(patch, dict) or type(patch.get("fixed")) is not bool
                    or type(patch.get("preserved")) is not bool or not isinstance(patch.get("reason"), str)
                    or not patch["reason"].strip()):
                raise ValueError("须分别复核局部问题、原有收益并说明理由")
            refs = validate_refs(patch.get("after_refs"), after.as_dict())
            prior = {r["segment_id"]: r["text"] for r in plan["staged_text"]}
            edits = [s.segment_id for s in after.segments if s.segment_id in prior and prior[s.segment_id] != s.text]
            if not any(r["segment_id"] in edits for r in refs):
                raise ValueError("补救引文未覆盖授权范围内的实际变化")
            if plan.get("contract"):
                assigned = {e["segment_id"]: e["speaker"] for e in plan["contract"]["edits"]}
                actual = {s.segment_id: s.speaker for s in after.segments if s.segment_id in assigned}
                if actual != assigned or set(assigned) != set(prior):
                    raise ValueError("授权片段或原说话人不匹配")
                if patch["fixed"] and (set(edits) != set(assigned)
                                       or not set(edits).issubset({r["segment_id"] for r in refs})):
                    raise ValueError("声称补救完成时，必须修改并引用每个授权片段")
            result["repair"] = dict(fixed=patch["fixed"], preserved=patch["preserved"], reason=patch["reason"],
                                    after_refs=refs, changed=edits)
        return reconcile_length(result, before, after, bounds)

    return _review(prompt, data, grounded, client, model)


def mechanical(before, after, previous, candidate):
    """These objective checks are independent of the model's opinion."""
    problems = rubric.structure_barriers(after.as_dict())
    if (before.characters != after.characters or before.title != after.title
            or set(before.all_speakers) - set(after.all_speakers)):
        problems.append("角色表、题名或原发言角色丢失")
    old, new = previous.fact_audit, candidate.fact_audit
    prior = {(v["words"], v["declared"]) for v in old.get("literal_counts", [])}
    if any((v["words"], v["declared"]) not in prior for v in new.get("literal_counts", [])):
        problems.append("新增引文字数错误")
    bounds = new.get("character_check") or {}
    if bounds.get("in_range") is False:
        distance = lambda s: max(bounds["minimum"] - s, s - bounds["maximum"], 0)
        if distance(bounds["count"]) >= distance(sum(len(s.text) for s in before.segments)):
            problems.append("篇幅超界，距规定范围没有缩小")
    return problems


def fact_transitions(previous, candidate):
    """Unify the single-read regression signals used for escalation and retention."""
    def state(row):
        cause = (row.get("causal_test") or {}).get("relation")
        if row.get("status") == "violated" or cause == "substituted":
            return "violated"
        if row.get("status") != "satisfied" or cause == "uncertain":
            return "uncertain"
        return "satisfied"

    prior = previous.fact_audit.get("requirements", [])
    hard = clauses(candidate.fact_audit.get("edit_plan", {}).get("hard_requirements", ""))
    for row in candidate.fact_audit.get("requirements", []):
        text = row["requirement"]
        current = state(row)
        if current == "satisfied":
            continue
        explicit = any(same_clause(text, q) for q in hard)
        if not explicit and current == "uncertain":
            continue
        earlier = [state(q) for q in prior if same_clause(q["requirement"], text)]
        if earlier and all(v == "satisfied" for v in earlier):
            yield text, current, explicit


def decide(before, after, previous, candidate, records, release):
    """Keep meaningful work, never trade a certified hard fact or a release for fluency."""
    report = candidate.revision_review
    duplicate = repeated_draft(after, records)
    if duplicate is not None:
        return "rollback", f"正文重复第 {duplicate} 轮，没有新的可听改变"
    if not report.get("valid") or "checks" not in report:
        return "technical", "未取得有效的整稿核验，保留上版"
    checks, risk, edit = report["checks"], report["risk"], report["edit"]
    problems = mechanical(before, after, previous, candidate)
    problems.extend(t["reason"] for t in [*checks, risk] if t["status"] == "new")
    if candidate.fact_audit.get("edit_plan", {}).get("local_rescue"):
        repair = report.get("repair", {})
        if not (repair.get("fixed") and repair.get("preserved") and repair.get("changed")
                and edit["task_status"] == "met"):
            problems.append("未同时证实局部修复和原有收益：" + repair.get("reason", "证据不足"))
    doubts = [t["reason"] for t in [*checks, risk] if t["status"] == "uncertain"]
    # Newly violated explicit requirements may not be overruled by a creative preference.
    for text, current, explicit in fact_transitions(previous, candidate):
        matching = next((t for t in checks if same_clause(t["requirement"], text)), None)
        if matching and (
            (matching.get("unchanged_on_recheck") and matching["status"] == "existing")
            or (matching.get("consistent_on_recheck") and matching["status"] in ("safe", "fixed"))
        ):
            # Agreement of two cited comparisons permits retention only. Single-read
            # blockers remain in the fact audit and continue to prevent publication.
            continue
        if matching and matching["status"] in ("uncertain", "new"):
            continue  # already held or vetoed above
        if current == "uncertain":
            doubts.append("原已满足的硬条件待核：" + text)
        elif explicit or not matching or matching["status"] not in ("safe", "existing"):
            problems.append("已满足条款出现违反：" + text)
        elif matching["status"] == "safe":
            doubts.append("两次核验对原已满足条款意见相反：" + text)
    # An unchanged gap may persist only in an ineligible working copy.
    carry = [t["requirement"] for t in checks if t["status"] == "existing"]
    candidate.fact_audit["whole_open"] = carry
    report.update(resolved_ids=[t["id"] for t in checks if t["status"] == "fixed"],
                  introduced_severe_ids=[t.get("id", "risk") for t in [*checks, risk] if t["status"] == "new"],
                  uncertain_ids=[t.get("id", "risk") for t in [*checks, risk] if t["status"] == "uncertain"],
                  editorial_review=dict(task_status=edit["task_status"], tradeoff=edit["reason"]),
                  all_vetoes=problems+doubts)
    if problems or edit["net"] == "worse":
        return "rollback", "。".join(problems) if problems else edit["reason"]
    if doubts or edit["net"] == "uncertain":
        return "hold", "。".join(doubts) if doubts else edit["reason"]
    if not release(previous) and release(candidate):
        return "rollback", "保留已有可发布稿，候选仍有发布障碍：" + release(candidate)[0]
    if not edit["changed"] and not report["resolved_ids"]:
        return "rollback", "改稿收益没有落在实际变化的引文上"
    if report.get("core_review") and not report["resolved_ids"] and edit["task_status"] == "missed":
        return "rollback", "未落实核心任务，也未证实事实修复"
    if edit["net"] == "same" and not report["resolved_ids"] and edit["task_status"] != "met":
        return "rollback", "未证实实质收益或任务落实，保留上版"
    if not edit["changed"] and edit["net"] == "better":
        return "hold", "整体改善引文与实际改动不符"
    suffix = "，仅作中间稿" if release(candidate) else ""
    return "accept", (edit["reason"].rstrip("。；， ") if suffix else edit["reason"]) + suffix
