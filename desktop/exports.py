"""Plain text, Word, HTML, timed captions, audio and portable project exports."""

import html
from pathlib import Path
import shutil
from audio_drama.revision_policy import same_clause
from audio_drama.review_state import decision_score, current_review, text_ready
from studio_data import display, save, media_file, grade_labels, verdict
import measurements


def lines(story):
    return [display(s["speaker"]) + "：" + s["text"] for s in story["segments"]]


def stamp(ms):
    minutes, ms = divmod(int(ms), 60000)
    seconds, ms = divmod(ms, 1000)
    return f"{minutes // 60:02}:{minutes % 60:02}:{seconds:02},{ms:03}"


_SINGLE = {"satisfied": "满足", "violated": "违反", "uncertain": "待核"}
_PAIRED = {
    "existing": "仍有缺口", "new": "新增问题", "uncertain": "待核",
    "fixed": "已修复", "safe": "未见新增问题",
}


def _disagreement(evaluation, item):
    """Compare only checks for the same quoted requirement, never nearby prose."""
    review = evaluation.get("revision_review") or {}
    if not review.get("valid"):
        return None
    original = item.get("status")
    for check in review.get("checks", []):
        paired = check.get("status")
        if paired not in _PAIRED or not same_clause(item.get("requirement", ""), check.get("requirement", "")):
            continue
        if (original == "satisfied" and paired in {"existing", "new", "uncertain"}
                or original == "violated" and paired in {"safe", "fixed"}
                or original == "uncertain" and paired in {"safe", "fixed", "new", "existing"}):
            return check
    return None


def requirement_label(evaluation, item):
    """Keep the single-read assessment visible alongside a differing paired read."""
    label = _SINGLE.get(item.get("status"), "待核")
    check = _disagreement(evaluation, item)
    return f"单稿{label} · 对读{_PAIRED[check['status']]}" if check else label


def _whole_notes(review):
    """Report editorial progress independently of the decision to keep the draft."""
    edit = review.get("edit") or {}
    effect = review.get("editorial_review") or {}
    execution = review.get("task_execution") or {}
    task = execution.get("status") or edit.get("task_status") or effect.get("task_status")
    task_label = {"met": "已完成", "partial": "部分完成", "missed": "未完成",
                  "uncertain": "待核", "unrated": "未核验"}.get(task, "待核")
    net_label = {"better": "改善", "same": "相当", "worse": "退化",
                 "uncertain": "待核"}.get(edit.get("net"), "未核验")
    retained = review.get("accepted", execution.get("retained"))
    decision = "保留" if retained is True else {
        "hold": "待核", "rescue": "暂存", "technical": "核验未完成", "rollback": "回滚"
    }.get(review.get("outcome"), "未采纳" if retained is False else "待定")
    parts = [f"<p><b>核心任务{task_label} · 净效果{net_label} · {decision}</b></p>"]
    reason = edit.get("reason") or effect.get("tradeoff")
    if reason:
        parts.append("<p>" + html.escape(str(reason)) + "</p>")
    for key, title in (("before_refs", "原稿"), ("after_refs", "候选")):
        quotes = [
            html.escape(str(ref.get("segment_id", ""))) + "　" + html.escape(str(ref["quote"]))
            for ref in edit.get(key, []) if isinstance(ref, dict) and ref.get("quote")
        ]
        if quotes:
            parts.append("<p><b>" + title + "</b>　" + "<br>".join(quotes) + "</p>")
    risk = review.get("risk") or {}
    if risk.get("status") in {"new", "uncertain"} and risk.get("reason"):
        label = "新增风险" if risk["status"] == "new" else "风险待核"
        parts.append(f"<p><b>{label}</b>　" + html.escape(str(risk["reason"])) + "</p>")
    return parts


def editorial_notes(evaluation):
    """Use the same evidence and acceptance caveat on screen and in HTML."""
    esc = html.escape
    audit = evaluation.get("fact_audit") or {}
    plan = audit.get("edit_plan") or {}
    review = evaluation.get("revision_review") or {}
    editor = plan.get("editor") or plan.get("editor_fallback")
    summary = evaluation.get("assessment", {})
    sections = []
    if summary:
        summary_label = "可进入录音准备" if summary.get("ready") else "暂未达标"
        raw = summary.get("raw_quality", evaluation.get("overall_score"))
        value = decision_score(evaluation)
        if isinstance(raw, (int, float)) and value is not None:
            sections.append(f"<p><b>八维原分 {raw:.3f} · 判定分 {value:.3f} · {summary_label}</b></p>")
        # Exact quotations already have an adjacent issue or requirement row in both views.
        listed = {item.get("requirement") for item in audit.get("requirements", [])}
        listed.update(item.get("evidence") for item in evaluation.get("issues", []))
        for reason in summary.get("fact_barriers", []):
            if reason not in listed:
                sections.append("<p>" + esc(reason) + "</p>")
        for reason in summary.get("quality_barriers", []):
            sections.append("<p>" + esc(reason) + "</p>")
        change = review.get("quality_change")
        if change:
            sections.append(f"<p>已证变化 {change['verified_delta']:+.3f}　可能范围 {change['lower']:+.3f} 至 {change['upper']:+.3f}</p>")
            for key, row in change["dimensions"].items():
                if row["status"] == "unchanged":
                    continue
                status = {"verified": "已核实", "pending": "待核", "drift": "无跨档依据",
                          "duplicate": "重复效果"}.get(row["status"], "")
                sections.append("<p>" + esc(grade_labels(evaluation)[key]) +
                                f" {row['verified']:+g} 档 · {status}　" +
                                esc(row.get("problem", row.get("reason", ""))) + "</p>")
    for item in audit.get("requirements", []):
        check = _disagreement(evaluation, item)
        if check:
            sections.append("<p><b>复核分歧　" + requirement_label(evaluation, item) + "</b><br>"
                            + esc(item["requirement"]) + "<br>" + esc(check.get("reason", "")) + "</p>")
    if editor and editor.get("core"):
        sections.append("<p><b>核心任务</b>　" + esc(editor["core"]) + "</p>")
        if editor.get("acceptance"):
            sections.append("<p><b>验收</b>　" + esc(editor["acceptance"]) + "</p>")
        for suggestion in editor.get("optional") or []:
            sections.append("<p><b>可选建议</b>　" + esc(suggestion) + "</p>")
    elif editor:
        label = "编辑建议" if plan.get("editor") else "转定向修复"
        sections.append("<p><b>" + label + "　</b>" + esc(editor.get("feedback", "")) + "</p>")
        if editor.get("acceptance_check"):
            sections.append("<p><b>预期效果　</b>" + esc(editor["acceptance_check"]) + "</p>")
    if review.get("edit") or (plan.get("whole_script") and review.get("task_execution")):
        sections.extend(_whole_notes(review))
        return "".join(sections)
    parts = sections
    effect = review.get("editorial_review")
    if effect:
        status = {"worse": "退化", "uncertain": "待核", "equivalent": "相当"}.get(
            effect.get("outcome"), "改善" if effect.get("verified_gain") else "改善证据不足")
        parts.append("<p><b>听觉表现 · " + status + "　</b>" + esc(effect.get("reason", "")) + "</p>")
        for key, title in (("previous_refs", "原稿"), ("candidate_refs", "候选")):
            for ref in effect.get(key, []):
                parts.append("<p>" + title + "　" + esc(ref.get("segment_id", "")) + "　"
                             + esc(ref.get("quote", "")) + "</p>")
    return "".join(parts)



def repeat_review_note(history, item):
    """Report evaluator spread only for identical text, brief and grading scheme."""
    key = item.get("review_key")
    ev = item.get("evaluation") or {}
    if not key or not item.get("story") or decision_score(ev) is None:
        return ""
    group = []
    for row in history:
        other = row.get("evaluation") or {}
        if (row.get("review_key") == key and row.get("story") == item["story"]
                and other.get("metric_profile") == ev.get("metric_profile")
                and other.get("protocol_version") == ev.get("protocol_version")
                and decision_score(other) is not None):
            group.append(other)
    if len(group) < 2:
        return ""
    scores = [decision_score(x) for x in group]
    facts = {x.get("assessment", {}).get("facts_passed") for x in group}
    conflict = True in facts and False in facts
    if min(scores) == max(scores) and not conflict:
        return ""
    note = (f"同稿复评 {len(group)} 次 · 判定分 {min(scores):.3f}–{max(scores):.3f}。"
            "正文和题面相同，分差单列为复评波动。")
    if conflict:
        note += "不同轮次的事实核验结论有分歧，请对照证据。"
    return '<p style="color:#935010"><b>' + note + '</b></p>'


def report(p):
    esc = html.escape
    chunks = [
        '<!doctype html><meta charset="utf-8"><style>body{max-width:880px;margin:40px auto;font:16px/1.8 Microsoft YaHei,sans-serif}article{border-top:1px solid #bbc;padding:14px 0}pre{white-space:pre-wrap}</style>',
        "<h1>" + esc(p["title"]) + "</h1><p>" + esc(p.get("stop", "")) + "</p>",
    ]
    chunks.append("<h2>当前稿 · 可配音性</h2>" + measurements.details(p["story"], p.get("plan"), p.get("voices")))
    prior = None
    retained = current_review(p)
    state = "当前稿待评审" if not retained else ("文本已达标" if text_ready(p) else "文本待审")
    chunks.append("<p><b>" + state + "</b>　八维评审采用核验后的判定分，旧量表沿用原分。</p>")
    for r in p["history"]:
        e = r["evaluation"]
        chunks.append(
            "<article><h2>"
            + esc(r["label"])
            + " · "
            + verdict(r["accepted"], e)
            + "</h2>"
        )
        chunks.append(repeat_review_note(p["history"], r))
        chunks.append(
            "<p>"
            + (f"判定分 {decision_score(e):.3f}" if decision_score(e) is not None else "未评审")
            + "　"
            + esc(str(r["decision"]))
            + "</p>"
        )
        chunks.append("<details><summary>" + measurements.summary(r["story"]) + "</summary>"
                      + measurements.details(r["story"]) + "</details>")
        if e.get("dimensions"):
            chunks.append(
                "<p>分项判定　"
                + "　".join(
                    esc(grade_labels(e).get(k, k))
                    + " "
                    + esc(str(e.get("assessment", {}).get("decision_scores", {}).get(
                        k, v.get("score") if isinstance(v, dict) else v)))
                    for k, v in e["dimensions"].items()
                )
                + "</p>"
            )
        audit=e.get("fact_audit", {})
        chunks.append(editorial_notes(e))
        for item in (audit.get("closure_check") or {}).get("classification_conflicts", []):
            chunks.append("<p><b>终局判定待核　</b>" + esc(item.get("entity", ""))
                          + "　" + esc(item.get("reason", "")) + "</p>")
        release=audit.get("release_decision", {})
        if release:
            chunks.append("<p>保留稿 " + esc(str(release.get("retained_score", ""))) + " 分　"
                          + ("已达标" if release.get("retained_eligible") else "待审") + "</p>")
        for goal in audit.get("edit_plan", {}).get("tasks", []):
            chunks.append("<p>改稿目标　" + esc(goal.get("action","")) + "<br>验收　"
                          + esc(goal.get("acceptance", "")) + "</p>")
        for check in e.get("revision_review", {}).get("targets", []):
            state={"resolved":"已修好","unresolved":"尚未修好"}.get(check.get("status"), "待核")
            chunks.append("<p>" + state + "　" + esc(check.get("reason", "")) + "</p>")
        if prior is not None and audit.get("changed_ids"):
            def index(s):
                return {x.get("segment_id") or f"s{i:04d}":v
                        for i,(x,v) in enumerate(zip(s["segments"],lines(s)),1)}
            a,b=index(prior),index(r["story"])
            chunks.append("<details><summary>相对上一保留稿的实际改动</summary>")
            for k in audit["changed_ids"]:
                chunks.append("<p>" + esc(k) + "<br>改前　" + esc(a.get(k,"（新增）"))
                              + "<br>改后　" + esc(b.get(k,"（删除）")) + "</p>")
            chunks.append("</details>")
        if r["accepted"]:
            prior=r["story"]
        for pending in audit.get("pending_hard_requirements", []):
            chunks.append(
                "<p style='color:#984b14'>硬要求未确认　" + esc(pending) + "</p>"
            )
        for req in e.get("fact_audit", {}).get("requirements", []):
            status = requirement_label(e, req)
            chunks.append(
                "<p><b>"
                + status
                + "</b>　"
                + esc(req["requirement"])
                + "<br>"
                + esc(req.get("reason", ""))
                + "</p>"
            )
        for issue in e.get("issues", []):
            chunks.append(
                "<p>"
                + esc(str(issue.get("evidence", "")))
                + "<br>"
                + esc(str(issue.get("action", "")))
                + "</p>"
            )
        chunks.append(
            "<details><summary>查看正文</summary><pre>"
            + esc("\n".join(lines(r["story"])))
            + "</pre></details></article>"
        )
    return "".join(chunks)


def export(p, folder, path):
    dest = Path(path)
    fmt = dest.suffix.lower()
    story = p["story"]
    rows = lines(story)
    if fmt == ".json":
        status = "设定已变更" if "设定已变更" in p.get("status", "") else "导入工程"
        save(dest, dict(p, audio={}, status=status, speakability=measurements.project_metrics(p)))
    elif fmt == ".txt":
        dest.write_text("\n".join(rows), encoding="utf-8-sig")
    elif fmt == ".docx":
        from docx import Document
        from docx.shared import Pt
        from docx.oxml.ns import qn

        d = Document()
        s = d.styles["Normal"]
        s.font.size = Pt(11.5)
        s.font.name = "Microsoft YaHei"
        s.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")
        d.add_heading(p["title"], 0)
        for r in story["segments"]:
            a = d.add_paragraph()
            a.add_run(display(r["speaker"]) + "　").bold = True
            a.add_run(r["text"])
        d.save(dest)
    elif fmt == ".html":
        dest.write_text(report(p), encoding="utf-8")
    elif fmt in (".wav", ".srt", ".mp3"):
        source = media_file(p, folder)
        if not source:
            raise ValueError("请先合成当前版本的整剧")
        if fmt == ".wav":
            shutil.copyfile(source, dest)
        if fmt == ".srt":
            starts = p["audio"]["starts"] + [round(p["audio"]["duration"] * 1000)]
            assert len(starts) == len(rows) + 1
            dest.write_text(
                "\n\n".join(
                    f"{n + 1}\n{stamp(starts[n])} --> {stamp(starts[n + 1])}\n{line}"
                    for n, line in enumerate(rows)
                ),
                encoding="utf-8-sig",
            )
        if fmt == ".mp3":
            import soundfile as sf
            import lameenc

            wav, rate = sf.read(source, dtype="int16")
            enc = lameenc.Encoder()
            enc.set_in_sample_rate(rate)
            enc.set_channels(1)
            enc.set_bit_rate(128)
            enc.set_quality(2)
            dest.write_bytes(enc.encode(wav.tobytes()) + enc.flush())
    else:
        raise ValueError("请使用列表中的文件扩展名")
