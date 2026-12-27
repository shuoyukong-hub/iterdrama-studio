"""Behavioral tests of dependency gating, materialised permissions and counterfactual scoring."""
from copy import deepcopy
from unittest.mock import patch
import json
import unittest

from audio_drama.generator import refine_story, _story_from_data
from audio_drama.orchestrator import run_loop
from audio_drama.staged_revision import (
    Checkpoint, validate_plan, prepare, verify_steps, step_objections, message, edit_pool,
)
from audio_drama.targeted_revision import RepairQueue
from test_shared_rubric import line, texts, model_answers
from test_targeted_revision import change, evaluation, fault


def operation(sid, note="补交接", speaker="甲", op="replace", mode="speech"):
    return dict(op=op, anchor=sid, instruction=note, speaker=speaker, mode=mode)


def plan(*edits):
    return dict(steps=[dict(depends_on=i, check=("交出票" if not i else "确认已收到票"), edits=[op])
                       for i, op in enumerate(edits)])


def verdict(n, story, pos, status="met"):
    return dict(number=n, status=status, reason="逐字核验", evidence_refs=[line(story, pos)])


class StagedTests(unittest.TestCase):
    def setUp(self):
        self.a = texts()[0]
        self.problem = fault(self.a, 0, "ticket", "先交出票再确认收到")
        self.problem["edit"].update(target_ids=["s0001", "s0002"], operation="structural")
        self.first = evaluation(self.a, self.problem)
        self.queue = RepairQueue()
        self.step = self.queue.choose(self.a, self.first)
        self.raw = plan(operation("s0001"), operation("s0002", "确认已收到票"))

    def test_bad_dependencies_overlap_and_budget(self):
        for value in (0, 2, True, -1):
            raw = deepcopy(self.raw)
            raw["steps"][1]["depends_on"] = value
            with self.assertRaises(ValueError):
                validate_plan(raw, self.step, 2)
        with self.assertRaises(ValueError):
            validate_plan(self.raw, self.step, 1)
        with self.assertRaises(ValueError):
            validate_plan(plan(operation("s0001"), operation("s0001")), self.step, 2)
        with self.assertRaises(ValueError):
            validate_plan(plan(operation("s0001"), operation("s0002"), operation("s0003")), self.step, 2)

    def test_reject_role_or_mode_mismatch(self):
        bad = [operation("s0001", speaker="乙"), operation("s0002", mode="action"),
               operation("s0001", speaker="narrator", mode="action"), operation("s0001", "旁白补充动作"),
               operation("s0001", speaker="乙", op="after"), operation("s0019"),
               operation("s0001", "必须亲口回读", "narrator", "before", "action")]
        for row in bad:
            with self.assertRaises(ValueError):
                validate_plan(plan(row), self.step, 2)

    def test_no_two_insertions_in_same_gap(self):
        with self.assertRaises(ValueError):
            validate_plan(plan(operation("s0001", op="after"), operation("s0002", op="before")), self.step, 2)

    def test_lock_cannot_be_used_as_anchor(self):
        self.step.brief["protected_ids"] = ["s0001"]
        self.assertNotIn("s0001", edit_pool(self.step))
        with self.assertRaises(ValueError):
            validate_plan(plan(operation("s0001")), self.step, 1)

    def test_insert_own_narration_adjusts_scene_and_requires_filling(self):
        self.a.story_core = {"scenes": [dict(segment_start=1, segment_end=1),
                                        dict(segment_start=2, segment_end=3)]}
        raw = plan(operation("s0001", speaker="narrator", mode="action", op="after"))
        spec = validate_plan(raw, self.step, 1)
        first = prepare(self.step, spec, 1, 1, 1)
        self.assertEqual(first.brief["allowed_ids"], ["s0004"])
        self.assertEqual([z.segment_id for z in first.source.segments], ["s0001", "s0004", "s0002", "s0003"])
        self.assertEqual([z["segment_end"] for z in first.source.story_core["scenes"]], [2, 4])
        self.assertEqual(self.a.story_core["scenes"][1]["segment_start"], 2)
        self.assertEqual(first.source.segments[1].speaker, "narrator")
        with self.assertRaises(ValueError):
            _story_from_data(first.source.as_dict(), 20)
        with patch("audio_drama.generator.llm_chat", return_value=("", change(4, "甲递出车票。"))):
            candidate, _, _ = refine_story(first.source, "车票", sparse=True, allowed_ids=["s0004"],
                                           client=object(), model="fixture")
        self.assertEqual(candidate.segments[1].text, "甲递出车票。")
        self.assertFalse(self.queue.vetoes(first, candidate))

    def test_insert_dialogue_before_claim(self):
        raw = plan(operation("s0002", op="before"))
        first = prepare(self.step, validate_plan(raw, self.step, 1), 1, 1, 1)
        self.assertEqual(first.source.segments[1].speaker, "甲")
        self.assertEqual(first.source.segments[2], self.a.segments[1])

    def test_time_is_content_not_a_speaker_label(self):
        notes = plan(operation("s0001", "交代19:55的车次"))
        self.assertIn("19:55", validate_plan(notes, self.step, 1)[0]["edits"][0]["instruction"])

    def test_writer_only_sees_current_task(self):
        first = prepare(self.step, validate_plan(self.raw, self.step, 2), 1, 1, 1)
        text = message(first.source, first.brief, "")
        self.assertNotIn("确认已收到票", text)
        self.assertIn("交出票", text)
        self.assertEqual(first.brief["tasks"][0]["acceptance"], "先交出票再确认收到")

    def test_no_replay_from_different_baseline(self):
        first = prepare(self.step, validate_plan(self.raw, self.step, 2), 1, 1, 1)
        tmp = Checkpoint(first, first.source, 2)
        with self.assertRaises(ValueError):
            tmp.continuation(self.a, self.first, 7)
        with self.assertRaises(ValueError):
            tmp.continuation(self.a, deepcopy(self.first), 1)

    def test_evidence_must_hit_the_current_change(self):
        first = prepare(self.step, validate_plan(self.raw, self.step, 2), 1, 1, 1)
        b = deepcopy(self.a)
        b.segments[0].text = "车票给你。"
        with self.assertRaises(ValueError):
            verify_steps([], first.brief, self.a, b)
        wrong = verify_steps([verdict(1, b, 1)], first.brief, self.a, b)
        self.assertFalse(wrong[0]["verified"])
        self.assertTrue(step_objections(first, dict(valid=True, milestone_checks=wrong)))
        self.assertTrue(verify_steps([verdict(1, b, 0)], first.brief, self.a, b)[0]["verified"])

    def exercise(self, *, terminal="resolved", second_status="met", first_status="met", harm=False):
        a = self.a
        b = deepcopy(a)
        b.segments[0].text = "这张车票给你。"
        c = deepcopy(b)
        c.segments[1].text = "票我拿到了！"
        old = deepcopy(self.problem)
        old["evidence_refs"] = [line(b, 0)]
        grades = [self.first, evaluation(b, old), evaluation(c)]
        def check(story, n, status):
            last = n == 2
            return dict(targets=[dict(issue_id="ticket", status=status, candidate_issue_ids=[] if last else ["ticket"],
                                      reason="核对是否交接并确认", candidate_evidence_refs=[line(story, n-1)])],
                        candidate_issues=[] if last else [dict(issue_id="ticket", origin="pre_existing",
                            reason="仍未确认", previous_evidence_refs=[line(a)], candidate_evidence_refs=[line(b)])],
                        milestone_checks=[verdict(1, story, 0, second_status if last else first_status)]
                                       + ([verdict(2, story, 1)] if last else []),
                        dimension_impacts=[], additional_regressions=[])
        first = check(b, 1, "unresolved")
        if harm:
            first["additional_regressions"] = [fault(b, 0, "harm", "出现他人的票")]
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=grades),
              model_answers([self.raw, first, check(c, 2, terminal)]),
              patch("audio_drama.generator.llm_chat", side_effect=[
                  ("", change(1, b.segments[0].text)), ("", change(2, c.segments[1].text))]) as writer):
            result = run_loop("车票", seed_story=a, active_revision=True, max_iterations=3, writer_client=object(),
                              writer_model="test", evaluator_client=object(), evaluator_model="test", verbose=False)
        self.assertEqual(writer.call_count, len(result.iterations) - 1)
        return result

    def test_two_steps_verified_together_no_intermediate_promotion(self):
        result = self.exercise()
        self.assertEqual([r.accepted for r in result.iterations], [True, False, True],
                         [r.evaluation.revision_review.get("error", r.decision) for r in result.iterations])
        staging, merged = result.iterations[1:]
        self.assertEqual(staging.evaluation.revision_review["outcome"], "staged")
        self.assertFalse(staging.evaluation.fact_audit["release_decision"]["retained"])
        review = merged.evaluation.revision_review
        self.assertEqual(review["patch"]["protected"], {"s0001": 3, "s0002": 3})
        self.assertEqual(review["dependency"]["writer_base"], 2)
        self.assertEqual(review["dependency"]["scored_against"], 1)
        self.assertEqual(result.story.segments[0].text, "这张车票给你。")

    def test_parent_failure_rolls_back_both(self):
        result = self.exercise(terminal="unresolved")
        self.assertEqual(len(result.iterations), 3)
        self.assertIs(result.story, self.a)
        self.assertFalse(result.iterations[-1].evaluation.revision_review["patch"]["protected"])

    def test_broken_prerequisite_vetoes_apparent_parent_success(self):
        result = self.exercise(second_status="miss")
        self.assertEqual(len(result.iterations), 3)
        self.assertIs(result.story, self.a)
        self.assertIn("第1步", result.iterations[-1].decision)

    def test_harm_or_unverified_prerequisite_cannot_stage(self):
        for settings in (dict(first_status="miss"), dict(harm=True)):
            result = self.exercise(**settings)
            self.assertEqual(len(result.iterations), 2)
            self.assertIs(result.story, self.a)
            self.assertEqual(result.iterations[-1].evaluation.revision_review["outcome"], "rollback")

