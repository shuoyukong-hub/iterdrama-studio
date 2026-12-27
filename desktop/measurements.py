"""Shared script measurements for the review screen, HTML and portable projects."""

from html import escape

from audio_drama.speakability import measure, plan_metrics

LABELS = {
    "long_dialogue": "长对白",
    "stage_direction": "疑似动作或音效标记",
    "invalid_speaker": "说话人标注异常",
    "empty": "空片段",
}


def project_metrics(project):
    return dict(
        current=measure(project["story"]),
        plan=plan_metrics(
            project["story"], project.get("plan"), project.get("voices", {})
        ),
        versions=[
            dict(
                label=item["label"],
                accepted=item["accepted"],
                metrics=measure(item["story"]),
            )
            for item in project["history"]
        ],
    )


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def summary(story):
    m = measure(story)
    return (
        f"长对白 {m['long_count']}/{m['dialogue_segments']}　"
        f"角色覆盖 {m['speaking_roles']}/{m['declared_roles']}　"
        f"标记疑点 {m['direction_count']}　说话人异常 {m['invalid_count']}"
    )


def details(story, plan=None, voices=None, links=False):
    m = measure(story)
    mean = f"{m['mean_length']:.1f}" if m["mean_length"] is not None else "—"
    p95 = m["p95_length"] if m["p95_length"] is not None else "—"
    maximum = m["max_length"] if m["max_length"] is not None else "—"
    sections = [
        f"<p>正文 {m['characters']} 字符，{m['segments']} 段。对白 {m['dialogue_segments']} 段，占正文字符 {percent(m['dialogue_share'])}。</p>",
        f"<p>每段对白平均 {mean} 字符，P95 {p95}，最长 {maximum}。"
        f"超过 40 字符 {m['long_count']} 段（{percent(m['long_rate'])}）。</p>",
        f"<p>有对白的角色 {m['speaking_roles']} / {m['declared_roles']}（{percent(m['role_coverage'])}）。"
        f"说话人异常 {m['invalid_count']} 段（{percent(m['invalid_rate'])}），空片段 {m['empty_count']} 段。"
        f"含疑似动作或音效标记的对白 {m['direction_count']} 段（{percent(m['direction_rate'])}）。</p>",
    ]
    sections.append(f"<p>连续同角色超过 40 字符的段组 {len(m['consecutive_long_runs'])} 处，"
                    f"数字读法待核 {len(m['reading_check_ids'])} 段。仅提示复听风险。</p>")
    if m["homophone_roles"]:
        sections.append("<p>同音角色名　"+escape("，".join("、".join(v) for v in m["homophone_roles"]))+"</p>")
    if m["missing_roles"]:
        sections.append(
            "<p>未发言角色　" + escape("、".join(m["missing_roles"])) + "</p>"
        )
    pm = plan_metrics(story, plan, voices or {})
    if pm:
        change = pm["mean_intensity_change"]
        sections.append(
            f"<p>演绎计划共 {pm['plan_rows']} 行，与正文对齐 {pm['aligned']} 行。"
            f"计划音色与预设一致 {pm['voice_matches']}/{m['segments']}（{percent(pm['voice_match_rate'])}）。"
            f"同角色相邻发言的强度绝对差均值 {change if change is not None else '—'}（{pm['intensity_pairs']} 对）。"
            "此处只核对导演计划，实际克隆音色由本地绑定决定。</p>"
        )
    sections.append(
        "<p style='color:#606780'>按片段正文计数，含标点。长对白沿用项目的 40 字符提示线。括号内动作和音效关键词仅供人工复核。无分母时显示 —。这些指标独立于剧本评分。</p>"
    )
    for finding in m["findings"]:
        i = finding["index"]
        row = story["segments"][i - 1]
        heading = f"第 {i} 段 · " + "、".join(LABELS[k] for k in finding["flags"])
        if links:
            heading = f'<a href="ref:{escape(finding["segment_id"])}">{heading}</a>'
        sections.append(
            f"<p><b>{heading}</b>　{len(row['text'])} 字符<br>{escape(row['text'])}</p>"
        )
    return "".join(sections)
