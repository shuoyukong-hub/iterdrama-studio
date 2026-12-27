"""Deterministic regression invariants. No credentials, network calls or historical corpus needed."""

import unittest
from unittest.mock import patch
from test_revision_protocol import story, ev, issue, refs, review
from audio_drama.evaluator import (
    _validate_revision_review,
    _anchor_revision_scores,
    enforce_length,
    pending_requirements,
    reconcile_revision_review,
)
from audio_drama.orchestrator import _is_release_ready, run_loop, _revision_blocker
from audio_drama.generator import _apply_replacements, _preserve_untouched_segments
from audio_drama.revision_policy import (
    ReviewBudget,
    clauses,
    merge_causal_trace,
    finalize_requirement,
    terminal_cue,
    last_mention,
    changed_ids,
    creative_hint,
)
from audio_drama.revision_step import make_step, can_compress, vetoes
from audio_drama.focused_review import check_credit, check_origin_disputes, check_omissions
from audio_drama.speakability import measure


def draft(text="递给你了。"):
    o = story()
    o.segments[0].text = text
    return o


def diagnosis(s, finding="old", label="票根由甲交给乙"):
    a = ev(s, [issue(s, finding)], 3.8)
    a.fact_audit = dict(
        requirements=[dict(requirement=label, status="violated", issue_id=finding)],
        pending_hard_requirements=[label],
    )
    return a


def hint(s):
    return creative_hint(
        dict(
            axis="agency",
            problem="回应重复",
            listener_effect="听不出人物选择",
            action="改成明确的请求",
            acceptance_check="作出选择",
            preserve="保留钥匙归属",
            evidence_refs=refs(s),
            target_ids=["s0001"],
        ),
        s,
    )


class RevisionTests(unittest.TestCase):
    def test_r01_independent_negative_state(self):
        s = story()
        q = dict(
            requirement="听到鼓声才在五点前出发",
            status="satisfied",
            evidence_refs=refs(s),
            parts=[dict(aspect="时序", status="violated", issue_id="time", evidence_refs=refs(s))],
        )
        finalize_requirement(q, s)
        merge_causal_trace(
            q,
            dict(
                evidence_refs=refs(s),
                relation="supported",
                reason="因果成立",
                expected_trigger="鼓声",
                actual_trigger="鼓声",
                effect="出发",
            ),
        )
        self.assertEqual(
            ("violated", "time", "supported"), (q["status"], q["issue_id"], q["causal_test"]["relation"])
        )
        self.assertTrue(q["trace_history"])
        self.assertTrue(q["parts"][0]["part_id"].startswith(q["clause_id"]))

    def test_r01_bad_quote_fails(self):
        s = story()
        row = dict(
            requirement="听见后才答复",
            status="satisfied",
            evidence_refs=refs(s),
            parts=[
                dict(
                    aspect="时序",
                    status="satisfied",
                    evidence_refs=[dict(segment_id="s0002", quote="不存在")],
                )
            ],
        )
        with self.assertRaises(ValueError):
            finalize_requirement(row, s)

    def test_r02_header_and_old_risk(self):
        a, b = story(), draft()
        x, y = diagnosis(a), diagnosis(b, "new", "日落时变为玻璃")
        header = "以下四条均为必须满足的要求："
        self.assertEqual(["票根由甲交给乙"], clauses(header + "\n票根由甲交给乙。"))
        x.fact_audit["requirements"].append(dict(requirement=header, status="violated", issue_id="old"))
        y.fact_audit["requirements"].append(dict(requirement="票根由甲交给乙", status="satisfied"))
        y.revision_review = _validate_revision_review(review(a, b, origin="pre_existing"), a, b, x, y)
        reconcile_revision_review(y, x, b, y.revision_review)
        self.assertTrue(y.revision_review["accepted"])
        self.assertEqual("", _revision_blocker(a, b, x, y))
        self.assertFalse(_is_release_ready(y))
        y.revision_review["candidate_issues"][0]["previous_evidence_refs"] = []
        self.assertTrue(_revision_blocker(a, b, x, y))

    def test_r02_actual_omission_only(self):
        a, b = story(), draft()
        x, y = diagnosis(a), ev(b)
        y.fact_audit = dict(requirements=[], pending_hard_requirements=["票根由甲交给乙"])

        def ask(system, data, validate):
            return validate(
                dict(
                    checks=[
                        dict(
                            requirement=data["requirements"][0],
                            status="satisfied",
                            reason="已交接",
                            evidence_refs=refs(b),
                        )
                    ]
                )
            )

        budget = ReviewBudget()
        check_omissions(x, y, b, ask, budget)
        self.assertFalse(y.fact_audit["pending_hard_requirements"])
        y.fact_audit["requirements"][0]["status"] = "violated"
        check_omissions(x, y, b, ask, budget)
        self.assertEqual(budget.remaining, 1)
        self.assertEqual(y.fact_audit["requirements"][0]["status"], "violated")

    def test_hard_labels_not_bound_as_requirements(self):
        headers = "题面：\nH1：甲取回箱子。\n② 乙关门。\n一、验收要求："
        self.assertEqual(clauses(headers), ["甲取回箱子", "乙关门"])
        checked = [dict(requirement="H1：甲取回箱子", status="satisfied")]
        self.assertEqual(pending_requirements(["甲取回箱子"], checked), [])
        self.assertEqual(clauses("18：00 接班。三号柜要上锁。"), ["18：00 接班", "三号柜要上锁"])

    def test_unrelated_edit_cannot_discharge_goal(self):
        from audio_drama.revision_policy import bind_actual_changes

        a, b = story(), story()
        b.segments[2].text = "仅修改了无关段"
        x = ev(a, [issue(a)])
        raw = review(a, b)
        bind_actual_changes(a, b, x, raw)
        self.assertEqual(raw["targets"][0]["status"], "uncertain")
        revised = review(a, b)
        revised["targets"][0]["candidate_evidence_refs"].append(
            dict(segment_id="s0003", quote=b.segments[2].text)
        )
        bind_actual_changes(a, b, x, revised)
        self.assertEqual(revised["targets"][0]["status"], "resolved")

    def test_r03_new_serious_issue_veto(self):
        a, b = story(), draft("照片转了半圈，左右就成了镜像。")
        x = ev(a, [issue(a)], 3.6)
        y = ev(b, [issue(b, "new")], 5)
        r = _validate_revision_review(review(a, b, origin="introduced"), a, b, x, y)
        reconcile_revision_review(y, x, b, r)
        self.assertFalse(r["accepted"])
        self.assertEqual(["new"], r["introduced_severe_ids"])

    def test_r04_measured_overrun_needs_budget_and_clean_repair(self):
        for n in (1005, 1023):
            b = draft("长" * (n - sum(len(s.text) for s in story().segments[1:])))
            y = ev(b, [], 4.6)
            enforce_length(b, y, (800, 1000))
            y.revision_review = dict(
                valid=True,
                selected_ids=["old"],
                resolved_ids=["old"],
                introduced_severe_ids=["measured-length"],
                targets=[dict(issue_id="old", status="resolved")],
            )
            self.assertEqual(n, y.fact_audit["character_check"]["count"])
            for remaining, used, expected in ((0, False, False), (1, True, False), (1, False, True)):
                self.assertEqual(can_compress(y, [], remaining=remaining, used=used), expected)
            self.assertFalse(can_compress(y, ["原已满足的硬要求退化"], remaining=1, used=False))
            step = make_step(story(), diagnosis(story()), rescue=(b, y))
            self.assertEqual(step.kind, "compression")
            self.assertEqual(step.brief["net_character_range"], [800 - n, 1000 - n])

    def test_r04_only_compress_once_from_candidate_and_verify_against_kept(self):
        a, b, c = story(), draft("重复" * 10), draft("甲交给了乙。")
        x, y, z = ev(a, [issue(a)], 4.3), ev(b, [], 4.6), ev(c, [], 4.7)
        for s, e in ((a, x), (b, y), (c, z)):
            enforce_length(s, e, (6, 18))

        def verify(old, new, prior, current, **kw):
            self.assertIs(old, a)
            ok = new is c
            if ok:
                self.assertIs(kw["rescue_story"], b)
            current.revision_review = dict(
                valid=True,
                accepted=ok,
                decision="复核",
                selected_ids=["old"],
                resolved_ids=["old"],
                introduced_severe_ids=[] if ok else ["measured-length"],
                targets=[dict(issue_id="old", status="resolved")],
            )

        with (
            patch("audio_drama.orchestrator.evaluate_story", side_effect=[x, y, z]),
            patch("audio_drama.orchestrator.verify_revision", side_effect=verify),
            patch("audio_drama.orchestrator.refine_story", side_effect=[(b, "", ""), (c, "", "")]) as edit,
        ):
            out = run_loop("测试", seed_story=a, verbose=False, max_iterations=3)
        self.assertIs(edit.call_args_list[-1].kwargs["current_story"], b)
        self.assertIs(out.story, c)
        self.assertEqual([r.accepted for r in out.iterations], [True, False, True])
        self.assertEqual(out.iterations[-1].phase, "compression")

    def test_r05_single_verified_score_only(self):
        a, b = story(), draft()
        x, y = ev(a, [], 4.6), ev(b, [], 4.6)
        x.dimensions["plot_structure"].score = 3.8
        x.dimensions["creativity"].score = 4.1
        y.revision_review = dict(accepted=True, resolved_ids=[])
        _anchor_revision_scores(a, b, x, y, y.revision_review)

        def ask(system, data, validate):
            self.assertEqual(list(data["dimensions"]), ["plot_structure"])
            return validate(
                dict(
                    impacts=[
                        dict(
                            dimension="plot_structure",
                            reason="补齐交接使结局成立",
                            previous_refs=refs(a),
                            candidate_refs=refs(b),
                        )
                    ]
                )
            )

        check_credit(a, b, x, y, ask, ReviewBudget())
        self.assertEqual(y.dimensions["plot_structure"].score, 4.6)
        self.assertEqual(y.dimensions["creativity"].score, 4.1)

    def test_r05_same_change_not_multiplied(self):
        a, b = story(), draft()
        x, y = ev(a, [], 3.2), ev(b, [], 4.9)
        impacts = [
            dict(dimension=k, reason="有变化", previous_refs=refs(a), candidate_refs=refs(b))
            for k in ("creativity", "plot_structure", "prose_quality")
        ]
        _anchor_revision_scores(a, b, x, y, dict(resolved_ids=[], dimension_impacts=impacts))
        self.assertEqual(sum(dim.score > 3.2 for dim in y.dimensions.values()), 1)

    def test_r06_terminal_variants_and_recollection(self):
        for phrase in ["末次短哨", "终场那声短哨", "最后一次短哨", "最后一声短哨"]:
            self.assertEqual(terminal_cue(phrase + "才让他出门"), "短哨")
        b = draft("排练，短哨响起。")
        b.segments[1].text = "正式开始，短哨一响他就出门。"
        b.segments[2].text = "想起刚才那声短哨。"
        self.assertEqual(last_mention(b, "短哨")["segment_id"], "s0002")

    def test_r07_remote_change_invalidates_local_confidence(self):
        a, b = story(), story()
        b.segments[2].text = "其实昨晚她先把结果告诉我了。"
        x, y = ev(a), diagnosis(b, "new", "不能提前泄密")
        x.fact_audit["requirements"] = [dict(requirement="不能提前泄密", status="satisfied")]
        r = review(a, b, origin="pre_existing")

        def ask(system, data, validate):
            self.assertEqual(data["changed_ids"], ["s0003"])
            return validate(
                dict(
                    checks=[
                        dict(
                            issue_id="new",
                            origin="introduced",
                            reason="新增泄密",
                            previous_refs=refs(a),
                            candidate_refs=refs(b),
                        )
                    ]
                )
            )

        check_origin_disputes(a, b, x, y, r, ask, ReviewBudget())
        self.assertFalse(r["candidate_issues"][0]["same_risk_confirmed"])
        y.revision_review = dict(r, valid=True)
        self.assertTrue(vetoes(a, b, x, y))

    def test_r08_scoped_patch_preserves_everything_else(self):
        a = story()
        targets = ev(a, [issue(a)]).revision_payload()
        b = _apply_replacements(a, targets, dict(replacements=[dict(segment_id="s0001", text="交给你。")]))
        self.assertEqual(changed_ids(a, b), {"s0001"})
        self.assertEqual(a.segments[1:], b.segments[1:])
        for row in (
            dict(segment_id="s0002", text="越界"),
            dict(segment_id="s0001", speaker="乙", text="改人"),
        ):
            with self.assertRaises(ValueError):
                _apply_replacements(a, targets, dict(replacements=[row]))
        b.segments[0].speaker = "乙"
        with self.assertRaises(ValueError):
            _preserve_untouched_segments(a, b, targets, "detail")

    def test_r08_id_and_metadata_do_not_count(self):
        a, b = story(), story()
        b.segments[0].segment_id = "other"
        b.title = "新标题"
        self.assertTrue(_revision_blocker(a, b, ev(a), ev(b)))

    def test_r09_craft_never_displaces_publishable_copy_on_regression(self):
        a, b = story(), draft()
        x, y = ev(a, [], 4.6), ev(b, [issue(b, "new")], 4.9)
        x.fact_audit["craft_opportunity"] = hint(a)

        def verify(old, new, prior, current, **kw):
            self.assertEqual(kwargs_id := kw["selected_ids"], ["craft-agency"])
            current.revision_review = dict(accepted=True, valid=True, resolved_ids=kwargs_id)

        with (
            patch("audio_drama.orchestrator.evaluate_story", side_effect=[x, y]),
            patch("audio_drama.orchestrator.verify_revision", side_effect=verify),
            patch("audio_drama.orchestrator.refine_story", return_value=(b, "", "")) as edit,
        ):
            out = run_loop("测试", seed_story=a, verbose=False)
        self.assertEqual(edit.call_count, 1)
        self.assertIs(out.story, a)
        self.assertTrue(out.passed)
        self.assertFalse(x.issues)
        self.assertFalse(out.iterations[-1].accepted)
        self.assertIn("可发布", out.iterations[-1].decision)

    def test_no_goal_no_rewrite(self):
        s = story()
        self.assertIsNone(creative_hint(dict(axis="voice"), s))
        with (
            patch("audio_drama.orchestrator.evaluate_story", return_value=ev(s, [], 4.7)),
            patch("audio_drama.orchestrator.refine_story", side_effect=AssertionError),
        ):
            self.assertEqual(len(run_loop("测试", seed_story=s, verbose=False).iterations), 1)

    def test_r10_total_followup_budget(self):
        b = ReviewBudget()
        self.assertEqual(
            [b.take(k) for k in ("causal", "missing_requirements", "score_evidence")], [True, True, False]
        )
        self.assertEqual(b.remaining, 0)

    def test_real_text_risk_metrics_do_not_gate(self):
        a = draft("四点钟，" + "走" * 26)
        a.segments[1].text = "走" * 25
        m = measure(a)
        self.assertEqual(len(m["consecutive_long_runs"]), 1)
        self.assertIn("s0001", m["reading_check_ids"])
        self.assertEqual(m["long_count"], 0)

    def test_r12_core_import_boundary(self):
        import ast
        from pathlib import Path
        from audio_drama import orchestrator

        for f in Path(orchestrator.__file__).parent.glob("*.py"):
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8-sig"))):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    self.assertNotRegex(
                        ast.unparse(n), r"\b(study|online|benchmark24|external_judge|replay)\b"
                    )
