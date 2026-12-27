"""One atomic, evidence-scoped repair per pass of the active eight-axis loop."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import re

from .information_flow import knowledge_questions
from .revision_policy import key, repair_plan, changed_ids
from .revision_step import EditStep


MAX_PATCH = 5


def _grams(text):
    text = key(text)
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _similar(a, b):
    x, y = _grams(a), _grams(b)
    return len(x & y) / max(1, min(len(x), len(y)))


def _signal(issue):
    return dict(
        ids=sorted(set((issue.edit or {}).get("target_ids", [])) |
                   {r["segment_id"] for r in issue.evidence_refs}),
        test=issue.acceptance_check, action=issue.action, evidence=issue.evidence,
    )


def same_goal(a, b):
    """An issue number is local to one read. Neither it nor a shared quote suffices."""
    area = set(a["ids"]) & set(b["ids"])
    if not area:
        return False
    if a.get("kind") or b.get("kind"):
        return (a.get("kind") == b.get("kind") == "knowledge"
                and a["speaker"] == b["speaker"] and
                (a["claim"] in b["claim"] or b["claim"] in a["claim"]))
    a_nums, b_nums = (set(re.findall(r"\d+", x["test"])) for x in (a, b))
    if a_nums and b_nums and a_nums.isdisjoint(b_nums):
        return False
    test, action = (_similar(a[k], b[k]) for k in ("test", "action"))
    if a["test"] and key(a["test"]) == key(b["test"]):
        return True
    # Two complaints can cite exactly the same sentence but request different corrections.
    scope = len(area) / min(len(a["ids"]), len(b["ids"]))
    return (scope >= .5 and max(test, action) >= .35 and
            (min(test, action) >= .16 or max(test, action) >= .65))


def _length_only(issue, check):
    if not check.get("issue_id"):
        return False
    if issue.issue_id == check["issue_id"]:
        return True
    test = issue.acceptance_check
    # Keep mixed goals separate. A proposed length AND content fix must pass both.
    return (str(check.get("minimum")) in test and str(check.get("maximum")) in test
            and bool(re.search("字数|篇幅|字符|计数", test)) and len(test) <= 50
            and not re.search("先|后才|线索|翻面|因果|动作|时序|交接|依据|结尾", test))


def _anchors(story, item, locked, length):
    segments = story.segments
    pos = {s.segment_id: i for i, s in enumerate(segments)}
    def available(ids):
        return list(dict.fromkeys(sid for sid in ids if sid in pos and sid not in locked))

    if length:
        # Distribute an expansion or compression across existing lines. Never rewrite a protected line.
        rows = [s for s in segments if s.segment_id not in locked]
        if item["count"] > item["maximum"]:
            rows.sort(key=lambda s: -len(s.text))
        else:
            rows.sort(key=lambda s: s.type != "narration")
        return sorted([s.segment_id for s in rows[:MAX_PATCH]], key=pos.get)
    ids = available(item["anchors"])
    if not ids:
        return []
    # A nearby narrator can carry an action that would sound like self-narration in dialogue.
    if (item["issue"] and (item["issue"].edit or {}).get("operation") != "replace"
            and len(ids) < MAX_PATCH and not any(segments[pos[i]].type == "narration" for i in ids)):
        near = [(abs(pos[i] - j), j, s.segment_id) for i in ids for j, s in enumerate(segments)
                if s.type == "narration" and s.segment_id not in locked and abs(pos[i] - j) <= 2]
        if near:
            ids.append(min(near)[2])
    return sorted(ids[:MAX_PATCH], key=pos.get)


@dataclass
class RepairQueue:
    attempted: list = field(default_factory=list)
    protected: dict = field(default_factory=dict)

    def choose(self, story, evaluation):
        check = evaluation.fact_audit.get("character_check", {})
        options = []
        groups = {}
        issues = sorted(evaluation.actionable_issues(),
                        key=lambda i: ({"critical": 0, "major": 2, "minor": 4}[i.severity],
                                       i.issue_id != check.get("issue_id"), i.issue_id.startswith("extra-")))
        for issue in issues:
            length = _length_only(issue, check)
            signal = _signal(issue)
            match = next((o for o in options if (o["length"] and length) or
                          (not o["length"] and not length and same_goal(signal, o["signal"]))), None)
            if match:
                groups[match["id"]].append(issue.issue_id)
                continue
            uid = issue.issue_id
            groups[uid] = []
            hints = (issue.edit or {}).get("target_ids") or [r["segment_id"] for r in issue.evidence_refs]
            options.append(dict(id=uid, issue=issue, length=length, signal=signal, anchors=hints,
                                rank=3 if length else {"critical": 0, "major": 2, "minor": 4}[issue.severity],
                                count=check.get("count"), maximum=check.get("maximum")))
        for uid, q in knowledge_questions(evaluation).items():
            sid = q["claim"]["segment_id"]
            signal = dict(kind="knowledge", speaker=q["speaker"], ids=[sid], claim=q["claim"]["quote"])
            if any(same_goal(signal, o["signal"]) for o in options):
                continue
            options.append(dict(id=uid, issue=None, question=q, length=False, signal=signal, anchors=[sid], rank=1))

        previous = [entry["signal"] for entry in self.attempted]
        skipped = []
        choices = []
        for option in sorted(options, key=lambda o: o["rank"]):
            ids = _anchors(story, option, self.protected, option["length"])
            if not ids:
                skipped.append(option["id"])
                continue
            if any((option["length"] and entry.get("length")) or same_goal(option["signal"], entry)
                   for entry in previous):
                skipped.append(option["id"])
                continue
            choices.append((option, ids))
        if not choices:
            return None
        item, ids = choices[0]
        issue = item["issue"]
        targets = [issue] if issue else []
        plan = repair_plan(evaluation, targets)
        if not issue:
            q = item["question"]
            plan["tasks"] = [dict(issue_id=item["id"], evidence=q["reason"],
                                  action=f'核实{q["speaker"]}说出“{q["claim"]["quote"]}”的依据。',
                                  acceptance="在此之前明确给出信息来源，或撤回该无依据的断言。")]
        plan.update(focused=True, selected_ids=[issue.issue_id] if issue else [],
                    question_id=None if issue else item["id"], allowed_ids=ids,
                    protected_ids=sorted(self.protected), signal=dict(item["signal"], length=item["length"]),
                    duplicates={k: v for k, v in groups.items() if v}, skipped=skipped,
                    deferred=[o["id"] for o in options if o is not item])
        return EditStep("targeted", story, evaluation, targets, plan)

    def finish(self, step, story, accepted, iteration, *, retained=None):
        self.attempted.append(dict(iteration=iteration, signal=step.brief["signal"], accepted=accepted))
        if accepted:
            for sid in changed_ids(retained if retained is not None else step.source, story):
                self.protected[sid] = iteration

    def vetoes(self, step, candidate):
        old = step.source
        if (candidate.characters != old.characters or candidate.story_core != old.story_core
                or candidate.title != old.title or
                [(s.segment_id, s.speaker, s.type) for s in candidate.segments] !=
                [(s.segment_id, s.speaker, s.type) for s in old.segments]):
            return ["局部修订改变了片段结构、标题或角色"]
        changed = changed_ids(old, candidate)
        if changed & (set(self.protected) | set(step.brief["protected_ids"])) or not changed.issubset(step.brief["allowed_ids"]):
            return ["局部修订改动了保护区或越界片段"]
        return []


_SLOT_REVIEW = """你是有声剧反馈评审员，只解释已确证的一项修订目标，不承担写作。不打分，不增加别的任务。
先辨清各说话人的身份、谁能知情、事件顺序和结尾。根据当前稿为 allowed_ids 逐段分配这一目标所需的功能。
同一角色前后不能自相矛盾。动作放入旁白，口头承诺、回读或确认须由本人说出。已正确且无须改的段填“保留”。
任务需要新增数字或时刻时，明确何处分配、必须满足什么关系，具体数值由作者自己定。不得代写可朗读的台词和旁白，
不要给出示例句、替换文字、引号、对白标签或舞台指令。仅给中文短指令，每段至多60字，说明由谁做什么或避免什么。
只输出 {"directions":{"实际片段ID":"对应功能"}}，键完整覆盖 allowed_ids。其他段只能作为背景，不得要求改动。"""


def validate_directions(data, allowed):
    rows = data.get("directions") if isinstance(data, dict) else None
    if not isinstance(rows, dict) or set(rows) != set(allowed):
        raise ValueError("directions 须逐一覆盖且仅覆盖授权片段")
    clean = {}
    for sid in allowed:
        value = rows[sid]
        if (not isinstance(value, str) or not 1 <= len(value.strip()) <= 60
                or re.search(r'[“”「」":：\r\n]', value)):
            raise ValueError(f"{sid} 仅接受60字以内的编辑指令，不含引语和说话人标签")
        clean[sid] = value.strip()
    if all(v == "保留" for v in clean.values()):
        raise ValueError("没有分配本轮目标")
    return clean


def assign_directions(step, characters, *, client, model):
    """Replace the open editor's brief with role-specific instructions. Never accept its text as a patch."""
    from .evaluator import _json_review
    from .model_router import get_client, get_model
    from .review_protocol import indexed_segments

    plan = step.brief
    allowed = plan["allowed_ids"]
    task = plan["tasks"][0]
    payload = dict(characters=characters, script=indexed_segments(step.source),
                   target={k: task[k] for k in ("evidence", "action", "acceptance")}, allowed_ids=allowed)
    return _json_review(_SLOT_REVIEW, payload, lambda d: validate_directions(d, allowed),
                        client=client if client is not None else get_client("evaluator"),
                        model=model or get_model("evaluator"), max_retries=1, max_new_tokens=1200)



def writer_message(story, plan, characters):
    task = plan["tasks"][0]
    positions = set(plan["allowed_ids"])
    lines, slots, removed = [], [], []
    for row in story.segments:
        role = "旁白" if row.type == "narration" else row.speaker
        label = f"{row.segment_id} {role}"
        if row.segment_id in positions:
            removed.append(f"{label}：{row.text}")
            slots.append(f"{row.segment_id} 仅写" + ("实际动作或过渡" if role == "旁白" else f"{role}本人说的话"))
            if direction := plan.get("directions", {}).get(row.segment_id):
                slots[-1] += f"。本段要求为{direction}"
            lines.append(f"{label}：【待补写】")
        else:
            lines.append(f"{role}：{row.text}")
    length = ""
    if plan["signal"]["length"]:
        low, high = plan["net_character_range"]
        length = f"\n全稿当前{plan['count']}字符，本次合计净字数变化须在{low:+}到{high:+}之间。"
    instruction = (task.get("edit") or {}).get("instruction")
    if instruction and key(instruction) != key(task["action"]):
        instruction = "具体操作：" + instruction + "\n"
    else:
        instruction = ""
    return (
        f"《{story.title}》人物：{characters}\n【已经抽掉的旧稿，有错误，切勿照抄】\n" + "\n".join(removed)
        + f"\n错误诊断：{task['evidence']}\n【全剧上下文，其余原句已经锁定】\n" + "\n".join(lines)
        + "\n【补写位置与身份】\n" + "\n".join(slots)
        + f"\n【必须在新写的正文中实现的唯一目标】\n{task['action']}\n{instruction}"
        + f"验收条件：{task['acceptance']}{length}\n"
        + "把缺失事件和具体信息真正写出来。未改的段落自动恢复原文。不要让旁白说角色的台词或代角色做决定。"
        "text 里只写能直接朗读的新句子，不含人名标签。只交替换段。"
        '格式为 {"replacements":[{"segment_id":"待补写的编号","text":"新正文"}]}。'
    )


def validate_patch(story, candidate, data):
    """Reject copied responses and speaker labels, never silently fix the writer's output."""
    if not data["replacements"]:
        return  # Explicit abstention goes through the ordinary no-op gate.
    changed = changed_ids(story, candidate)
    names = {s.speaker for s in story.segments} | {"旁白", "narrator"}
    label = re.compile(r"(?:^|[。！？；\n])\s*(?:" + "|".join(re.escape(n) for n in names if n) + r")\s*[：:]")
    def words(text):
        return re.sub(r"[\W_]", "", text)
    substantive = False
    for a, b in zip(story.segments, candidate.segments):
        if b.segment_id not in changed:
            continue
        if label.search(b.text) or "\n" in b.text or "【待补写】" in b.text:
            raise ValueError(f"{b.segment_id} 含说话人标签、换行或占位符。请只写本人的一句完整正文")
        substantive |= words(a.text) != words(b.text)
    if not substantive:
        raise ValueError("你提交的替换内容仍是原句或只改了标点。请按验收条件重写关键动作或对白，切勿复制旧句")



def carry_unchanged_questions(before, after, questions, candidate, review, plan):
    """An explicitly unresolved, untouched older doubt can wait, never disappear or count as fixed."""
    deferred = []
    changed = changed_ids(before, after)
    pending = candidate.fact_audit.setdefault("pending_knowledge", [])
    for row in review["knowledge_repairs"]:
        uid = row["question_id"]
        old = questions[uid]
        sid = old["claim"]["segment_id"]
        if (uid == plan.get("question_id") or row["status"] != "unresolved"
                or changed.intersection([sid] + [r["segment_id"] for r in old.get("sources", [])])
                or not any(r["segment_id"] == sid for r in row["candidate_refs"])):
            continue
        if not any(v["speaker"] == old["speaker"] and v["claim"] == old["claim"] for v in pending):
            pending.append(deepcopy({k: v for k, v in old.items() if k != "question_id"}))
        deferred.append(uid)
    return deferred

