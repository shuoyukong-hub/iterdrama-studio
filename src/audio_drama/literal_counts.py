"""Exact checks for explicit counts of quoted Chinese text, independent of model recall."""

import re

from .review_protocol import indexed_segments

_DIGITS = "零一二三四五六七八九"
_NUM = r"(?<![零一二两三四五六七八九十百千万\d])(?P<count>[1-9]\d?|[一二两三四五六七八九]|[一二三四五六七八九]?十[一二三四五六七八九]?)\s*(?:个汉|个|汉)?字"
_QUOTE = r'(?P<open>[“「『"])' + r'(?P<words>[\u3400-\u9fff，。、！？；：…—\s,.!?]+)' + r'(?P<close>[”」』"])'
_FORWARD = re.compile(_NUM + r"\s*[：:，,]?\s*" + _QUOTE)
_BACKWARD = re.compile(_QUOTE + r"\s*(?:这|共|一共|总共|就|只有|正好)\s*" + _NUM)
_ENDS = dict(zip('“「『"', '”」』"'))
_CAVEAT = re.compile(r"不止|不只|不是|不满|不到|至少|至多|超过|大概|不足|最多|最少|多于|少于|约|标点|算上|[到至~～—–-]$")
_CORRECTION = re.compile(r"说错|写错|数错|算错|纠正|算上标点|不对[，。！]|明明是|不是.{1,4}个?字|[？?]")


def _number(raw):
    if raw.isdecimal():
        return int(raw)
    raw = raw.replace("两", "二")
    if "十" not in raw:
        return _DIGITS.index(raw)
    tens, ones = raw.split("十")
    return 10 * _DIGITS.index(tens or "一") + _DIGITS.index(ones or "零")


def mismatches(story):
    rows = indexed_segments(story)
    for i, row in enumerate(rows):
        text = row["text"]
        for pattern in (_FORWARD, _BACKWARD):
            for m in pattern.finditer(text):
                if _ENDS[m["open"]] != m["close"]:
                    continue
                prefix = re.split(r"[，。！？；\n]", text[:m.start()])[-1][-10:]
                following = "".join(s["text"] for s in rows[i + 1:i + 3])
                if (_CAVEAT.search(prefix) or _CORRECTION.search(text)
                        or _CORRECTION.search(following.replace("？", "").replace("?", ""))):
                    continue  # Leave approximations, questions and explicit corrections to the reader.
                words = re.sub(r"[^\u3400-\u9fff]", "", m["words"])
                actual = len(words)
                count = _number(m["count"])
                if actual and count != actual:
                    yield dict(segment_id=row["segment_id"], position=i + 1, quote=m.group(),
                               words=words, declared=count, actual=actual)


def enforce(story, evaluation):
    """Keep these local editorial tasks distinct from major semantic defects."""
    from .evaluator import EvaluationIssue

    findings = list(mismatches(story))
    evaluation.fact_audit["literal_counts"] = findings
    used = {v.issue_id for v in evaluation.issues}
    for item in findings:
        sid = item["segment_id"]
        matched = next((v for v in evaluation.actionable_issues()
                        if re.search("字数|个字|汉字", v.evidence)
                        and any(r["segment_id"] == sid and r["quote"] in item["quote"] for r in v.evidence_refs)), None)
        if matched:
            item["issue_id"] = matched.issue_id
            continue
        uid = "quoted-count-" + sid
        while uid in used:
            uid += "-1"
        used.add(uid)
        item["issue_id"] = uid
        action = f"保留引文原意，将明确报出的字数改为{item['actual']}，或移除多余的字数断言。"
        evaluation.issues.append(EvaluationIssue(
            issue_id=uid, severity="minor", scope="segment", dimension="logic_coherence",
            issue_class="story_critical", impact="medium", segment_ids=[item["position"]],
            edit_segment_ids=[item["position"]],
            evidence=f"原句「{item['quote']}」声称{item['declared']}字，去掉标点和空白实际为{item['actual']}字。",
            evidence_refs=[dict(segment_id=sid, quote=item["quote"])],
            action=action, acceptance_check="明确报字数时，须与引文的实际汉字数一致。",
            edit=dict(operation="replace", target_ids=[sid], instruction=action),
        ))
