"""Regression tests for the v1 eight-axis protocol. All model responses here are local fixtures."""

import copy
import json
import unittest
from unittest.mock import patch

from study.unified_review import read_once, read_pair
from test_active_revision import comparison, draft
from test_open_edit import check_pass, fresh
from test_revision_protocol import ev, issue

from audio_drama import rubric
from audio_drama.evaluator import apply_evidence_caps, evaluate_story, verify_revision
from audio_drama.orchestrator import release_barriers, run_loop
from audio_drama.quality_change import (
    assess,
    decide_revision,
    measure,
    risk_or_doubt,
    validate_impacts,
)
from audio_drama.revision_policy import ReviewBudget
from audio_drama.revision_step import local_rescue, local_vetoes, make_step


def line(story, pos=0):
    row = story.segments[pos]
    return {"segment_id": row.segment_id, "quote": row.text}


def texts():
    a, b = draft("我有票。"), draft("票给你。我在这儿等。")
    a.segments[1].text, b.segments[1].text = "车到了。", "车到了，可我决定留下。"
    a.segments[2].text, b.segments[2].text = "门关了。", "我把车票撕了。"
    return a, b


def grade(story, **overrides):
    quotes = [dict(line(story, i), segment_id=f"p{i + 1}") for i in range(2)]
    return {
        "dimensions": {
            k: {
                "score": overrides.get(k, 4),
                "evidence_refs": quotes,
                "comment": "有可听出的后果",
                "boundary": "反应推动了下一步行动",
                "counter": "未见",
            }
            for k in rubric.LABELS
        },
        "strengths": ["有具体选择"],
    }


def replies(story, editor=None, **scores):
    return check_pass(story, editor)[:2] + [grade(story, **scores)]


def model_answers(rows):
    return patch("audio_drama.evaluator.llm_chat", side_effect=[("", json.dumps(x)) for x in rows])


def score(story, **scores):
    with model_answers(replies(story, **scores)):
        return evaluate_story(story, client=object(), model="test", premise="剧场", auto_fix=False)


def impact(a, b, axis="agency", effect=0, sign="gain"):
    return {
        "dimension": axis,
        "direction": sign,
        "previous_refs": [line(a)],
        "candidate_refs": [line(b)],
        "effect_ref": dict(line(b, effect), side="candidate"),
        "reason": f"{axis} 的改变有后文支持",
    }


def pair_reply(story, other, choose):
    # Determine the side at request time instead of assuming the candidate is B.
    def answer(system, payload, validate, **_):
        side = next(s for s in "AB" if payload[s][0]["text"] == story.segments[0].text)
        refs = {k + "_refs": [{"segment_id": "p1", "quote": payload[k][0]["text"]}] for k in "AB"}
        return validate(
            dict(
                choice=side if choose() else "tie", reason="人物有明确取舍", next_step="保留让票动作", **refs
            )
        )

    return answer


def decision(a, b, first, second, budget=None):
    return decide_revision(
        a, b, first, second, [], premise="剧场", characters="", budget=budget, client=object(), model="test"
    )


class EightAxisTests(unittest.TestCase):
    def test_complete_rubric(self):
        self.assertEqual(len(rubric.ANCHORS), 8)
        self.assertEqual(set(rubric.ANCHORS), set(rubric.LABELS))
        for anchors in rubric.ANCHORS.values():
            self.assertEqual(len(set(anchors)), 5)
            self.assertTrue(all(a in rubric.QUALITY_PROMPT for a in anchors))
        self.assertEqual(set(rubric.WEIGHTS.values()), {0.125})

    def test_cold_quality_read_and_exact_grade(self):
        a, _ = texts()
        a.title = "分组标记"
        a.story_core = {"theme": "不让评委看到的构思"}
        with model_answers(replies(a, fresh(a), agency=5)) as api:
            e = evaluate_story(a, premise="剧场", client=object(), model="fixture", prepare_editor=True)
        self.assertEqual(api.call_count, 3)
        self.assertEqual(e.overall_score, 4.125)
        self.assertEqual(e.as_dict()["metric_profile"], rubric.PROFILE)
        self.assertEqual(e.dimension_evidence["agency"][0], line(a))
        self.assertTrue(e.as_dict()["assessment"]["ready"])
        body = api.call_args.kwargs["messages"][1]["content"]
        for hidden in ("fact_audit", "editor", "s0001", "不让评委看到的构思", "分组标记", "knowledge_uses"):
            self.assertNotIn(hidden, body)
        self.assertEqual(e.fact_audit["quality_evidence"]["agency"]["anchor"], rubric.ANCHORS["agency"][4])

    def test_require_exact_keys_evidence_integers_and_boundaries(self):
        a, _ = texts()
        _, validate = rubric.quality_request(a, "", "")
        for value in (0, 6, 4.5, "4", True, None):
            with self.assertRaises(ValueError):
                validate(grade(a, agency=value))
        for key in ("evidence_refs", "counter", "comment", "boundary"):
            row = grade(a)
            row["dimensions"]["voice"].pop(key)
            with self.assertRaises(ValueError):
                validate(row)
        row = grade(a)
        row["dimensions"].pop("pace")
        with self.assertRaises(ValueError):
            validate(row)
        row = grade(a, agency=5)
        row["dimensions"]["agency"]["evidence_refs"] = [{"segment_id": "p1", "quote": "我有票"}] * 2
        with self.assertRaises(ValueError):
            validate(row)
        row["dimensions"]["agency"]["evidence_refs"] = [{"segment_id": "p1", "quote": "不存在"}]
        with self.assertRaises(ValueError):
            validate(row)

    def test_fact_veto_never_rewrites_quality(self):
        a, _ = texts()
        e = score(a, agency=5)
        e.issues = ev(a, [issue(a)]).issues
        apply_evidence_caps(e)
        self.assertEqual(e.overall_score, 4.125)
        self.assertEqual(e.score_adjustments, [])
        self.assertFalse(e.as_dict()["assessment"]["facts_passed"])
        self.assertIn("交接缺失", release_barriers(e))
        e.issues.clear()
        e.fact_audit["requirements"][0]["status"] = "uncertain"
        self.assertTrue(release_barriers(e))
        self.assertFalse(e.as_dict()["assessment"]["ready"])

    def test_grades_are_not_delivery(self):
        a, _ = texts()
        for changes in [{"conflict": 5, "audibility": 3}, {"agency": 5, "conflict": 5, "voice": 2}]:
            e = score(a, **changes)
            self.assertEqual(e.overall_score, 4)
            self.assertTrue(e.as_dict()["assessment"]["facts_passed"])
            self.assertTrue(release_barriers(e))
        self.assertFalse(release_barriers(score(a, agency=5, voice=3)))
        self.assertTrue(release_barriers(score(a, voice=3)))
        self.assertTrue(rubric.quality_barriers({"voice": 4}))

    def test_external_same_prompt_clean_identity_and_order(self):
        a, _ = texts()
        a.title = "BT2与先前判词"
        with self.assertRaises(ValueError):
            read_once(a, client=None, model="", premise="剧场")
        with model_answers(replies(a) + replies(a, agency=5)) as client:
            pair = read_pair(a, premise="剧场", client=object(), model="independent")
        self.assertEqual(pair["mean_quality"], 4.0625)
        self.assertEqual(pair["mean_dimensions"]["agency"], 4.5)
        self.assertEqual(len(pair["reads"]), 2)
        self.assertTrue(pair["ready"])
        self.assertFalse(pair["disputed"])
        self.assertNotIn(a.title, str(client.call_args_list))
        self.assertEqual(client.call_args.kwargs["messages"][0]["content"], rubric.QUALITY_PROMPT)

    def test_no_premise_still_eight(self):
        a, _ = texts()
        answers = replies(a)
        answers[1]["requirements"] = []
        with model_answers(answers):
            e = evaluate_story(a, client=object(), model="fixture")
        self.assertEqual(set(e.dimensions), set(rubric.LABELS))

    def test_external_disagreement_not_silently_passed(self):
        a, _ = texts()
        second = replies(a)
        second[1]["requirements"][0]["status"] = "uncertain"
        with model_answers(replies(a) + second):
            result = read_pair(a, premise="剧场", client=object(), model="independent")
        self.assertIsNone(result["ready"])
        self.assertTrue(result["disputed"])


class SignedRevisionTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.first = score(self.a)

    def delta(self, items, **changes):
        return assess(self.a, self.b, self.first, score(self.b, **changes), items)

    def test_one_change_can_earn_two_independent_outcomes(self):
        items = [impact(self.a, self.b), impact(self.a, self.b, "payoff", 2)]
        x = self.delta(items, agency=5, payoff=5)
        self.assertEqual(x["verified_delta"], 0.25)
        self.assertEqual(x["upper"], x["lower"])
        self.assertEqual(x["dimensions"]["agency"]["changed_ids"], ["s0001"])

    def test_same_effect_different_labels_only_once(self):
        x = self.delta(
            [impact(self.a, self.b, k) for k in ("agency", "emotion", "voice")], agency=5, emotion=5, voice=5
        )
        self.assertEqual(x["verified_delta"], 0.125)
        self.assertEqual(x["raw_delta"], 0.375)
        self.assertEqual(x["dimensions"]["emotion"]["status"], "duplicate")

    def test_deductions_need_the_same_proof(self):
        items = [impact(self.a, self.b, "voice", sign="loss"), impact(self.a, self.b, "emotion", 1)]
        x = self.delta(items, voice=3, emotion=5)
        self.assertEqual(x["verified_delta"], 0)
        self.assertEqual(x["dimensions"]["voice"]["verified"], -1)
        items[0]["direction"] = "stable"
        y = self.delta(items, voice=3, emotion=5)
        self.assertEqual(y["verified_delta"], 0.125)
        self.assertEqual(y["dimensions"]["voice"]["status"], "drift")

    def test_d8_loss_cannot_be_offset(self):
        x = self.delta(
            [
                impact(self.a, self.b),
                impact(self.a, self.b, "payoff", 1),
                impact(self.a, self.b, "audibility", 2, "loss"),
            ],
            agency=5,
            payoff=5,
            audibility=3,
        )
        self.assertEqual(x["verified_delta"], 0.125)
        self.assertEqual(risk_or_doubt(x)[0], "rollback")

    def test_uncertainty_bounds(self):
        x = self.delta([impact(self.a, self.b)], agency=5, emotion=3)
        self.assertEqual((x["lower"], x["upper"]), (0, 0.125))
        self.assertEqual(risk_or_doubt(x)[0], "hold")
        y = self.delta([impact(self.a, self.b)], agency=5, emotion=5)
        self.assertEqual(risk_or_doubt(y)[0], "")

    def test_repeated_or_punctuation_only_not_evidence(self):
        b = copy.deepcopy(self.a)
        b.segments[0].text += "！"
        result = assess(self.a, b, self.first, score(b, agency=5), [impact(self.a, b)])
        self.assertEqual(result["verified_delta"], 0)
        self.assertEqual(risk_or_doubt(result)[0], "hold")

    def test_impact_validation_rejects_duplicates_and_fake_refs(self):
        it = impact(self.a, self.b)
        with self.assertRaises(ValueError):
            validate_impacts([it, it], ["agency", "voice"], self.a, self.b)
        it["effect_ref"]["quote"] = "不存在"
        with self.assertRaises(ValueError):
            validate_impacts([it], ["agency"], self.a, self.b)

    def test_two_level_change_requires_cold_confirmation_keeps_raw(self):
        second = score(self.b, voice=2)
        review = {"dimension_impacts": [impact(self.a, self.b, "voice", sign="loss")]}

        def ask(prompt, visible, validate):
            self.assertNotIn("previous", visible)
            self.assertNotIn("旧结果", prompt)
            return validate({"dimensions": {"voice": grade(self.b, voice=3)["dimensions"]["voice"]}})

        budget = ReviewBudget()
        x = measure(self.a, self.b, self.first, second, review, ask, budget, "", "")
        self.assertEqual((len(budget.used), x["verified_delta"]), (2, -0.125))
        self.assertEqual(second.dimensions["voice"].score, 2)
        self.assertEqual(second.overall_score, 3.75)
        self.assertEqual(second.as_dict()["assessment"]["decision_quality"], 3.875)

    def test_no_cold_budget_no_automatic_release(self):
        second = score(self.b, emotion=2)
        x = measure(
            self.a,
            self.b,
            self.first,
            second,
            {"dimension_impacts": [impact(self.a, self.b, "emotion", sign="loss")]},
            None,
            ReviewBudget(remaining=1),
            "",
            "",
        )
        self.assertEqual(risk_or_doubt(x)[0], "hold")

    def test_two_swapped_reads_only_on_verified_tie(self):
        second = score(self.b)
        second.revision_review = {
            "valid": True,
            "accepted": True,
            "decision": "净改善",
            "quality_change": self.delta([]),
        }
        with patch(
            "audio_drama.evaluator._json_review", side_effect=pair_reply(self.b, self.a, lambda: True)
        ):
            outcome, _ = decision(self.a, self.b, self.first, second, ReviewBudget())
        self.assertEqual(outcome, "accept")
        self.assertEqual({r["candidate_side"] for r in second.revision_review["comparisons"]}, {"A", "B"})
        votes = iter([True, False])
        with patch(
            "audio_drama.evaluator._json_review", side_effect=pair_reply(self.b, self.a, lambda: next(votes))
        ):
            self.assertEqual(decision(self.a, self.b, self.first, second, ReviewBudget())[0], "rollback")
        self.assertEqual(decision(self.a, self.b, self.first, second, ReviewBudget(remaining=1))[0], "hold")

    def test_factual_repair_precedes_tie_but_severe_regression_vetoes(self):
        first, second = self.first, score(self.b)
        first.issues = ev(self.a, [issue(self.a)]).issues
        second.revision_review = {
            "valid": True,
            "accepted": True,
            "decision": "修复",
            "quality_change": self.delta([]),
            "resolved_ids": ["old"],
        }
        self.assertEqual(decision(self.a, self.b, first, second)[0], "accept")
        second.revision_review.update(introduced_severe_ids=["new"])
        self.assertEqual(decision(self.a, self.b, first, second)[0], "rollback")

    def test_verified_fact_repair_allows_small_cost_but_not_audibility_drop(self):
        self.first.issues = ev(self.a, [issue(self.a)]).issues
        for axis, expected in [("pace", "accept"), ("audibility", "rollback")]:
            second = score(self.b, **{axis: 3})
            change = self.delta([impact(self.a, self.b, axis, sign="loss")], **{axis: 3})
            second.revision_review = {
                "valid": True,
                "accepted": True,
                "decision": "修复",
                "quality_change": change,
                "resolved_ids": ["old"],
            }
            self.assertEqual(decision(self.a, self.b, self.first, second)[0], expected)

    def test_technical_failure_not_actual_rollback(self):
        second = score(self.b)
        second.revision_review = {"valid": False}
        self.assertEqual(decision(self.a, self.b, self.first, second)[0], "technical")

    def test_verified_case_with_two_distinct_consequences(self):
        second = score(self.b, agency=5, payoff=5)
        verdict = dict(
            comparison(self.a, self.b),
            dimension_impacts=[impact(self.a, self.b), impact(self.a, self.b, "payoff", 2)],
        )
        with model_answers([verdict]) as m:
            review = verify_revision(
                self.a,
                self.b,
                self.first,
                second,
                client=object(),
                model="fixture",
                editorial_goal=fresh(self.a),
            )
        self.assertEqual(m.call_count, 1)
        payload = json.loads(m.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["impact_axes"], ["agency", "payoff"])
        self.assertNotIn("overall_score", str(payload))
        self.assertEqual(review["quality_change"]["verified_delta"], 0.25)
        self.assertEqual(second.overall_score, 4.25)
        self.assertEqual(decision(self.a, self.b, self.first, second)[0], "accept")

    def test_local_copy_protects_unchanged_scope(self):
        candidate = score(self.b, agency=5)
        problem = issue(self.b, "new")
        problem["edit"]["target_ids"] = ["s0003"]
        candidate.issues = ev(self.b, [problem]).issues
        candidate.revision_review = {
            "valid": True,
            "targets": [],
            "introduced_severe_ids": ["new"],
            "quality_change": self.delta([impact(self.a, self.b)], agency=5),
        }
        step = make_step(self.a, self.first)
        step.kind = "active"
        step.brief["editor"] = fresh(self.a)
        repair = local_rescue(self.b, candidate, self.first, step)
        self.assertEqual(repair.brief["allowed_ids"], ["s0003"])
        self.assertIs(repair.verify_against, self.first)
        fixed = copy.deepcopy(self.b)
        fixed.segments[2].text = "我把票留给你了。"
        self.assertTrue(local_vetoes(repair, fixed, {}))
        self.assertFalse(local_vetoes(repair, fixed, candidate.revision_review))
        fixed.segments[1].text = "越界了。"
        self.assertTrue(local_vetoes(repair, fixed, {}))
        candidate.issues[0].edit["target_ids"] = ["s0001"]
        self.assertIsNone(local_rescue(self.b, candidate, self.first, step))

    def run_fixture(self, writes, grades):
        with (
            model_answers(grades) as grader,
            patch(
                "audio_drama.generator.llm_chat", side_effect=[("", json.dumps(x)) for x in writes]
            ) as writer,
        ):
            result = run_loop(
                "剧场",
                seed_story=self.a,
                active_revision=True,
                max_iterations=len(writes) + 1,
                writer_client=object(),
                writer_model="test",
                evaluator_client=object(),
                evaluator_model="test",
                enable_story_core=False,
                verbose=False,
            )
        self.assertEqual(result.total_api_calls, grader.call_count + writer.call_count)
        return result

    def test_full_active_loop(self):
        verdict = dict(comparison(self.a, self.b), dimension_impacts=[impact(self.a, self.b)])
        result = self.run_fixture(
            [self.b.as_dict()], replies(self.a, fresh(self.a)) + replies(self.b, agency=5) + [verdict]
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.final_score, 4.125)
        self.assertEqual(result.iterations[-1].score_delta, 0.125)
        self.assertEqual(result.evaluation.revision_review["outcome"], "accept")
        self.assertEqual(result.evaluation.fact_audit["before_verification"]["overall"], 4.125)

    def test_full_loop_d8_fails_despite_higher_grade(self):
        verdict = dict(
            comparison(self.a, self.b),
            dimension_impacts=[
                impact(self.a, self.b),
                impact(self.a, self.b, "payoff", 1),
                impact(self.a, self.b, "audibility", 2, "loss"),
            ],
        )
        result = self.run_fixture(
            [self.b.as_dict()],
            replies(self.a, fresh(self.a)) + replies(self.b, agency=5, payoff=5, audibility=3) + [verdict],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.final_score, 4.0)
        self.assertIs(result.story, self.a)
        last = result.iterations[-1]
        self.assertFalse(last.accepted)
        self.assertEqual(last.evaluation.overall_score, 4.125)
        self.assertIn("纯听", last.decision)

    def test_full_loop_local_repair_checked_against_retained_draft(self):
        damaged = replies(self.b, fresh(self.b), agency=5)
        problem = issue(self.b, "new")
        problem["edit"]["target_ids"] = ["s0003"]
        damaged[1]["issues"].append(problem)
        bad = dict(
            comparison(self.a, self.b, origin="introduced"), dimension_impacts=[impact(self.a, self.b)]
        )
        fixed = copy.deepcopy(self.b)
        fixed.segments[2].text = "你上车，我把票留给你。"
        patch_data = {"replacements": [{"segment_id": "s0003", "text": fixed.segments[2].text}]}
        good = dict(comparison(self.a, fixed), dimension_impacts=[impact(self.a, fixed)])
        result = self.run_fixture(
            [self.b.as_dict(), patch_data],
            replies(self.a, fresh(self.a)) + damaged + [bad] + replies(fixed, agency=5) + [good],
        )
        self.assertEqual([v.accepted for v in result.iterations], [True, False, True])
        self.assertEqual(result.iterations[1].evaluation.revision_review["outcome"], "rescue")
        self.assertEqual(result.final_score, 4.125)
        self.assertEqual(result.story.segments[2].text, fixed.segments[2].text)
        self.assertEqual(result.iterations[2].phase, "local")

    def test_p05_unchanged_button_operator_not_a_repair(self):
        old, new = texts()
        old.segments[0].text = "江琪按下按钮，铃声一点没响。"
        new.segments[0].text = "江琪按下按钮，屋里一点声都没有。"
        quotation = {"segment_id": "s0001", "quote": "江琪按下按钮"}
        finding = issue(old)
        finding["evidence_refs"] = [quotation]
        first, second = score(old), score(new)
        first.issues = ev(old, [finding]).issues
        result = comparison(old, new, old=True)
        result["targets"][0]["candidate_evidence_refs"] = [quotation]
        result["dimension_impacts"] = []
        with model_answers([result]):
            checked = verify_revision(old, new, first, second, client=object(), model="test")
        self.assertEqual(checked["targets"][0]["status"], "uncertain")
        self.assertFalse(checked["accepted"])
        self.assertEqual(checked["resolved_ids"], [])
        self.assertEqual(decision(old, new, first, second)[0], "hold")

    def test_unrelated_unchanged_followup_does_not_fund_extra_axis(self):
        self.b.segments[2].text = self.a.segments[2].text
        claimed = impact(self.a, self.b, "payoff", 2)
        x = self.delta([impact(self.a, self.b), claimed], agency=5, payoff=5)
        self.assertEqual(x["verified_delta"], 0.125)
        self.assertEqual(x["pending"], ["payoff"])
        claimed["context_reason"] = "门关了从一般转场变成让票后主动留下的结果"
        claimed["previous_refs"].append(line(self.a, 2))
        claimed["candidate_refs"].append(line(self.b, 2))
        y = self.delta([impact(self.a, self.b), claimed], agency=5, payoff=5)
        self.assertEqual(y["verified_delta"], 0.25)

    def test_exact_repeat_does_not_receive_a_second_grade(self):
        result = self.run_fixture([self.a.as_dict()], replies(self.a, fresh(self.a)))
        self.assertEqual(result.verification_calls, 0)
        self.assertEqual(result.iterations[-1].evaluation.fact_audit["reused_read"], 1)
        self.assertNotIn("reused_read", result.evaluation.fact_audit)
        self.assertEqual(result.iterations[-1].evaluation.revision_review["outcome"], "rollback")
        self.assertIs(result.story, self.a)

    def test_failed_assessment_has_no_fabricated_grade_or_rollback(self):
        good = replies(self.a, fresh(self.a))
        bad = replies(self.b)
        with (
            model_answers(good + bad[:2] + [{}] * 3),
            patch("audio_drama.generator.llm_chat", return_value=("", json.dumps(self.b.as_dict()))),
        ):
            result = run_loop(
                "剧场",
                seed_story=self.a,
                active_revision=True,
                max_iterations=2,
                writer_client=object(),
                writer_model="test",
                evaluator_client=object(),
                evaluator_model="test",
                enable_story_core=False,
                verbose=False,
            )
        self.assertEqual(len(result.iterations), 1)
        self.assertEqual(result.technical_events[0]["stage"], "assessment")
        self.assertIs(result.story, self.a)
        self.assertEqual(result.final_score, 4)

    def test_local_failed_recheck_preserves_baseline(self):
        damaged = replies(self.b, fresh(self.b), agency=5)
        problem = issue(self.b, "new")
        problem["edit"]["target_ids"] = ["s0003"]
        damaged[1]["issues"].append(problem)
        bad = dict(
            comparison(self.a, self.b, origin="introduced"), dimension_impacts=[impact(self.a, self.b)]
        )
        fixed = copy.deepcopy(self.b)
        fixed.segments[2].text = "车票丢了。"
        failed = replies(fixed, agency=5)
        failed[1]["issues"].append(problem)
        bad_again = dict(
            comparison(self.a, fixed, origin="introduced"), dimension_impacts=[impact(self.a, fixed)]
        )
        patch_data = {"replacements": [{"segment_id": "s0003", "text": fixed.segments[2].text}]}
        result = self.run_fixture(
            [self.b.as_dict(), patch_data],
            replies(self.a, fresh(self.a)) + damaged + [bad] + failed + [bad_again],
        )
        self.assertEqual([r.accepted for r in result.iterations], [True, False, False])
        self.assertEqual(result.iterations[1].evaluation.revision_review["outcome"], "rescue")
        self.assertEqual(result.iterations[-1].evaluation.revision_review["outcome"], "rollback")
        self.assertIs(result.story, self.a)

    def test_mixed_drift_can_change_gate_even_if_total_does_not_move(self):
        candidate = score(self.b, voice=3, dialogue=5)
        result = measure(
            self.a,
            self.b,
            self.first,
            candidate,
            {"dimension_impacts": [impact(self.a, self.b, k, sign="stable") for k in ("voice", "dialogue")]},
            None,
            ReviewBudget(remaining=0),
            "",
            "",
        )
        self.assertEqual(result["verified_delta"], 0)
        self.assertEqual(set(result["deferred"]), {"voice", "dialogue"})
        self.assertEqual(risk_or_doubt(result)[0], "hold")

    def test_material_dispute_gets_one_evidence_followup(self):
        candidate = score(self.b, agency=5)
        budget = ReviewBudget(remaining=1)

        def ask(prompt, body, validate):
            self.assertEqual(body["impact_axes"], ["agency"])
            self.assertNotIn("score", str(body))
            return validate({"dimension_impacts": [impact(self.a, self.b)]})

        review = {"dimension_impacts": [impact(self.a, self.b, sign="uncertain")]}
        result = measure(
            self.a, self.b, self.first, candidate, review, ask, None, "", "", followup_budget=budget
        )
        self.assertEqual(result["verified_delta"], 0.125)
        self.assertEqual(review["dimension_impacts"][0]["direction"], "uncertain")
        self.assertEqual(budget.used, ["quality_evidence"])

    def test_voice_evidence_needs_two_speakers(self):
        a = self.a
        other = copy.deepcopy(a.characters[0])
        other.name = "乙"
        a.characters.append(other)
        a.segments[2].speaker = "乙"
        _, validate = rubric.quality_request(a, "", "")
        answer = grade(a)
        with self.assertRaisesRegex(ValueError, "口吻"):
            validate(answer)
        answer["dimensions"]["voice"]["evidence_refs"] = [
            {"segment_id": "p1", "quote": a.segments[0].text},
            {"segment_id": "p3", "quote": a.segments[2].text},
        ]
        self.assertEqual(validate(answer)["dimensions"]["voice"]["score"], 4)

    def test_unresolved_new_clause_cannot_pass_with_other_repairs(self):
        self.first.issues = ev(self.a, [issue(self.a)]).issues
        candidate = score(self.b)
        candidate.fact_audit["requirements"][0]["status"] = "uncertain"
        candidate.revision_review = {
            "valid": True,
            "accepted": True,
            "decision": "修好",
            "resolved_ids": ["old"],
            "quality_change": self.delta([]),
        }
        self.assertEqual(decision(self.a, self.b, self.first, candidate)[0], "hold")
