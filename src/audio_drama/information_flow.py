"""Evidence for who knows a fact and how narrowly a role may act."""
from __future__ import annotations

import re

from .review_protocol import indexed_segments, validate_refs
from .revision_policy import key


INFORMATION_AUDIT = """
在事实核查结果的顶层增加 knowledge_uses 数组。先通读剧本，再从每个实际发言的角色倒查。
至少每人一行，优先选最需要解释其来源的具体台词，尤其是迟到、离场、隔墙、转接或私下谈话后的人物。
同一人口中其他影响关键行动的可疑事实也要列出。逐一核对终场前新增的具体数字、地点、人名、他人的私事。
听众或旁白知道某事不等于角色知道。先有结论后听到不能作为依据。角色明确在猜、在问、谈自己亲历或
常识的内容不用硬补解释。若引文来自他人或旁白，写明这位说话人当时怎样听到、目睹或获知此事。
每行格式 {"speaker":"正文原说话人","claim":{"segment_id":"实际对白段","quote":"逐字摘录"},
"access":"received|inferred|personal|question|missing|uncertain","sources":[],"reason":"知情途径或缺口"}。
received 表示由前文明确传递或看到，inferred 表示可以根据已知事实推断。两种都必须在 sources
引用更早的来源段，格式同 evidence_refs。personal 限亲历、自有资料、背景常识，question 限尚未当真的询问猜想。
只对影响理解且证据确有歧义的知情跳跃用 uncertain，注明要核实什么。明确的关键知情漏洞用 missing，
另给 issue_id 关联本轮 confirmed 的 story_critical 重大问题，问题引文须包含该台词。
若提供 restricted_requirements，逐字覆盖每一条。每条在 parts 中单列 aspect 为“范围限制”的子项，
检查从头到尾是否超越授权或接触了禁止的信息，引用最有可能越界的原句。正向任务完成不代表限制也满足。
检查时刻、时长及基准是否一致，区分旁白时间、角色看到的读数和实际时间。不要把人物说错又纠正当作矛盾。
"""

# Match restrictive operators rather than a list of approved verbs. "一只" is a classifier;
# the existing causal pass separately checks "只有…才…" and "只要…就…".
_SCOPE = re.compile(
    r"(?<![零一二三四五六七八九十百千万两每那这某几另半\d])只(?![是有要因怕，。！？])"
    r"|仅(?![有剩是])|限于|不得|禁止|不许|无权|听不[见到]|看不[见到]|不(?:能|可)"
)


def restricted_requirements(hard):
    return [s for s in hard if _SCOPE.search(s)]


def _scope_label(aspect):
    """Recognize a named scope part, never generic prose that mentions the label."""
    if not isinstance(aspect, str):
        return False
    label = aspect.strip()
    return label == "范围限制" or re.fullmatch(r"范围限制[ \t]*[:：][ \t]*[^\s:：].*", label) is not None


def validate_scope(audit, restricted):
    for clause in restricted:
        rows = [r for r in audit["requirements"] if key(r["requirement"]) == key(clause)]
        if not rows or not all(any(_scope_label(p.get("aspect")) for p in r.get("parts", [])) for r in rows):
            raise ValueError(f"该项须完整逐字列出并单查 parts 中的范围限制：{clause}")


def verify_sources(audit, story):
    """Validate evidence and chronology, leaving semantic judgements to the reviewer."""
    segments = indexed_segments(story)
    index = {s["segment_id"]: (i, s) for i, s in enumerate(segments)}
    if len(index) != len(segments):
        raise ValueError("知情核对要求片段 ID 唯一")
    speakers = {s["speaker"] for s in segments if s["type"] == "dialogue"}
    rows = audit.get("knowledge_uses")
    if not isinstance(rows, list):
        raise ValueError("knowledge_uses 必须逐个覆盖实际发言角色，纯旁白可用空数组")
    issues = {v["issue_id"]: v for v in audit["issues"]}
    evidence, covered, pending = [], set(), []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("知情记录需解释台词的来源或疑点")
        claim = validate_refs([row.get("claim")], story)[0]
        use, segment = index[claim["segment_id"]]
        who = row.get("speaker")
        if segment["type"] != "dialogue" or who != segment["speaker"]:
            raise ValueError(f"知情记录须引用 {who} 自己的对白")
        access = row.get("access")
        if access not in ("received", "inferred", "personal", "question", "missing", "uncertain"):
            raise ValueError("知情途径枚举无效")
        sources = validate_refs(row.get("sources", []), story, required=access in ("received", "inferred"))
        if any(index[r["segment_id"]][0] >= use for r in sources):
            raise ValueError(f"{who} 的信息来源须早于 {claim['segment_id']}，事后得知不能证明先前已知")
        item = dict(speaker=who, claim=claim, access=access, sources=sources, reason=row["reason"].strip())
        if access == "missing":
            issue = issues.get(row.get("issue_id"), {})
            if not (issue.get("status") == "confirmed" and issue.get("issue_class") == "story_critical"
                    and issue.get("severity") in ("major", "critical")
                    and any(r["segment_id"] == claim["segment_id"] for r in issue["evidence_refs"])):
                raise ValueError("明确的知情缺口须有同一对白的确证剧情重大问题")
            item["issue_id"] = issue["issue_id"]
        elif access == "uncertain":
            pending.append(item)
        covered.add(who)
        evidence.append(item)
    if missing := speakers - covered:
        raise ValueError("knowledge_uses 缺发言人 " + "、".join(sorted(missing)))
    audit["knowledge_uses"] = evidence
    audit["pending_knowledge"] = pending
    return audit


def knowledge_gaps(evaluation):
    return [f"{r['speaker']}（{r['claim']['segment_id']}）{r['reason']}"
            for r in evaluation.fact_audit.get("pending_knowledge", [])]


def new_doubts(previous, candidate):
    """Do not compare the wording of two explanations of the same unchanged line."""
    def identity(r):
        return (r["speaker"], r["claim"]["segment_id"], r["claim"]["quote"])

    old = {identity(r) for r in previous.fact_audit.get("pending_knowledge", [])}
    return [r for r in candidate.fact_audit.get("pending_knowledge", []) if identity(r) not in old]


KNOWLEDGE_REVIEW = """
另有 knowledge_questions，属待核知情来源，不能当作已确证的问题或并入 targets。
另返回 knowledge_repairs 数组，逐一覆盖 question_id。每项写 question_id、status、reason、
candidate_refs（候选中替代对白或删除位置的相邻原句，非空，含 segment_id 与逐字 quote）。
status 仅可用 withdrawn（全稿已不再断言该信息，包括换词、移位、拆句后的说法）、supported
（仍断言，但已写清在此之前从哪里获知）、unresolved（缺口仍在）、uncertain（存疑）。
supported 还须写 claim（该角色当前断言的 segment_id、quote）和 sources（明确的更早来源原句数组）。
逐条比较实际改动。仅变换措辞、补写事后解释、审稿未再提及旧疑点，均不算修复。
"""


def knowledge_questions(evaluation):
    questions = {}
    for item in evaluation.fact_audit.get("pending_knowledge", []):
        sid = item["claim"]["segment_id"]
        uid = f"knowledge-{sid}-{len(questions) + 1}"
        questions[uid] = dict(item, question_id=uid)
    return questions


def verify_knowledge_repairs(questions, answers, before, after):
    """A missing diagnosis is not proof. Require an explicit verdict and real changed evidence."""
    from .active_revision import changed_evidence

    if not questions:
        return []
    if (not isinstance(answers, list) or len(answers) != len(questions)
            or any(not isinstance(a, dict) for a in answers)
            or {a.get("question_id") for a in answers} != set(questions)):
        raise ValueError("knowledge_repairs 必须完整且唯一覆盖知情待核编号")
    rows = indexed_segments(after)
    index = {r["segment_id"]: (i, r) for i, r in enumerate(rows)}
    checks = []
    for answer in answers:
        old = questions[answer["question_id"]]
        claim = validate_refs([old["claim"]], before)[0]
        status = answer.get("status")
        reason = answer.get("reason")
        if status not in {"withdrawn", "supported", "unresolved", "uncertain"} or not isinstance(reason, str) or not reason.strip():
            raise ValueError("知情待核缺少有效结论或依据")
        refs = validate_refs(answer.get("candidate_refs"), after)
        check = dict(question_id=old["question_id"], speaker=old["speaker"], previous_claim=claim,
                     status=status, reason=reason, candidate_refs=refs, verified=False)
        if status == "withdrawn":
            stream = "".join(s["text"] for s in rows if s["type"] == "dialogue" and s["speaker"] == old["speaker"])
            if key(claim["quote"]) in key(stream):
                check["problem"] = "同一角色仍说出原断言"
            elif not changed_evidence(before, after, [claim], []):
                check["problem"] = "未找到撤销断言的实际改动"
            else:
                check["verified"] = True
        elif status == "supported":
            current = validate_refs([answer.get("claim")], after)[0]
            pos, speaker = index[current["segment_id"]]
            sources = validate_refs(answer.get("sources"), after)
            check.update(claim=current, sources=sources)
            if speaker["type"] != "dialogue" or speaker["speaker"] != old["speaker"]:
                check["problem"] = "被核验的断言与原发言人不符"
            elif any(index[r["segment_id"]][0] >= pos for r in sources):
                check["problem"] = "来源不早于断言"
            elif not changed_evidence(before, after, [], sources):
                check["problem"] = "候选未提供实际变动的前置来源"
            else:
                check["verified"] = True
        checks.append(check)
    return checks

