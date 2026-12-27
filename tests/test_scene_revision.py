"""Behavioral regression tests for scene editing, positive reversals and retained baselines."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from audio_drama import scene_revision as scene
from audio_drama.active_revision import validate_goal, validate_verdict, author_brief, decide
from audio_drama.orchestrator import run_loop
from audio_drama.quality_change import assess
from audio_drama.revision_step import make_step, local_rescue, local_vetoes
from test_open_edit import fresh
from test_shared_rubric import texts, line, score, impact, model_answers
from test_targeted_revision import evaluation, fault, change
from test_active_revision import comparison


class SceneTests(TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.plan = dict(objective="当场决定交票", preserve="仍然是三个人",
                         beats=[dict(segment_id="s0001", action="让票")])

    def test_real_scene_requires_current_evidence(self):
        goal = validate_goal(dict(fresh(self.a), scene=self.plan), self.a)
        msg = author_brief(dict(editor=goal))
        self.assertIn("当场决定交票", msg)
        self.assertIn(goal["acceptance_check"], msg)
        self.plan["beats"][0]["segment_id"] = "s0002"
        with self.assertRaises(ValueError):
            validate_goal(dict(fresh(self.a), scene=self.plan), self.a)
        self.plan["beats"][0]["segment_id"] = "not-present"
        with self.assertRaises(ValueError):
            validate_goal(dict(fresh(self.a), scene=self.plan), self.a)

    def test_editor_on_serialized_closure_payload(self):
        source = dict(fresh(self.a), scene=self.plan)
        self.assertEqual(validate_goal(source, self.a), validate_goal(source, self.a.as_dict()))

    def test_scope_does_not_override_safety(self):
        step = make_step(self.a, score(self.a))
        scene.protected_step(step, {"s0001": 2})
        self.assertTrue(scene.guard_errors(step, self.b))
        clone = deepcopy(self.a)
        clone.segments[1].text = "我留下。"
        self.assertEqual(scene.guard_errors(step, clone), [])
        clone.segments[0].speaker = "乙"
        self.assertTrue(scene.guard_errors(step, clone))

    def test_contradictory_role_verdict_is_not_an_action_change(self):
        a, b = self.a, self.b
        a.segments[0].text = "师傅让江琪按铃，江琪按了。"
        b.segments[0].text = "江琪照师傅的指示亲手按了门铃。"
        old, new = score(a), score(b)
        for grade, story, status in [(old, a, "violated"), (new, b, "satisfied")]:
            grade.fact_audit["requirements"] = [
                dict(requirement="师傅当面亲自按键", status=status, evidence_refs=[line(story)])]
        flips = scene.transitions(old, new)
        row = dict(id="F1", previous_action="江琪按键", candidate_action="江琪按键",
                   reason="均由租户按", result="fixed", previous_refs=[line(a)], candidate_refs=[line(b)])
        self.assertFalse(scene.fact_checks([row], flips, a, b)[0]["verified"])
        b.segments[0].text = "师傅亲自按键测试。"
        row.update(candidate_refs=[line(b)], candidate_action="师傅按键")
        self.assertTrue(scene.fact_checks([row], flips, a, b)[0]["verified"])
        with self.assertRaises(ValueError):
            scene.fact_checks([], flips, a, b)

    def test_goal_not_met_even_if_review_likes_other_changes(self):
        goal = validate_goal(dict(fresh(self.a), scene=self.plan), self.a)
        review = comparison(self.a, self.b)
        review["editorial_review"].update(task_status="missed", tradeoff="只压缩了尾声")
        validate_verdict(review, goal, self.a, self.b)
        review.update(valid=True, accepted=False, introduced_severe_ids=[], severity_escalations=[],
                      uncertain_ids=[], selected_ids=[], new_minor_count=0)
        decide(review, goal, shared=True)
        self.assertFalse(review["accepted"])
        self.assertFalse(review["editorial_review"]["verified_gain"])

    def test_verified_loss_has_priority_over_same_effect_gain(self):
        result = assess(self.a, self.b, score(self.a), score(self.b, dialogue=3, agency=5),
                        [impact(self.a, self.b), impact(self.a, self.b, "dialogue", sign="loss")])
        self.assertEqual(result["dimensions"]["dialogue"]["verified"], -1)
        self.assertEqual(result["dimensions"]["agency"]["verified"], 0)

    def test_after_verified_repair_editor_runs_under_locks(self):
        a = self.a
        b = deepcopy(a)
        b.segments[0].text = "我把票交给你。"
        old = evaluation(a, fault(a, 0, "A", "当场交票"))
        new = score(b)
        confirm = dict(targets=[dict(issue_id="A", status="resolved", reason="实际交票",
                       candidate_evidence_refs=[line(b)], candidate_issue_ids=[])],
                       candidate_issues=[], additional_regressions=[], dimension_impacts=[])
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=[old, new]),
              patch("audio_drama.orchestrator.propose", return_value=dict(stop=True, feedback="已完成")) as editor,
              model_answers([confirm]), patch("audio_drama.generator.llm_chat",
              return_value=("", change(1, b.segments[0].text)))):
            result = run_loop("剧场", seed_story=a, active_revision=True, max_iterations=3,
                              writer_client=object(), writer_model="test", evaluator_client=object(),
                              evaluator_model="test", enable_story_core=False, verbose=False)
        self.assertEqual(len(result.iterations), 2)
        self.assertTrue(result.iterations[-1].accepted, result.iterations[-1].decision)
        self.assertEqual(editor.call_count, 1)
        self.assertEqual(editor.call_args.args[1].brief["locked_lines"][0]["segment_id"], "s0001")
        self.assertIn("编辑建议停笔", result.stop_reason)

    def test_one_isolated_doubt_can_be_repaired_but_not_two(self):
        candidate = evaluation(self.b, fault(self.b, 2, "new", "门须关好"))
        first = score(self.a)
        candidate.revision_review = dict(valid=True, targets=[], uncertain_ids=["new"],
                          quality_change=assess(self.a, self.b, first, score(self.b, agency=5), [impact(self.a, self.b)]))
        step = make_step(self.a, first)
        step.kind = "targeted"
        step.brief["signal"] = {"length": False}
        local = local_rescue(self.b, candidate, first, step)
        self.assertIs(local.verify_against, first)
        self.assertTrue(local_vetoes(local, self.b, candidate.revision_review))
        candidate.revision_review["uncertain_ids"].append("another")
        self.assertIsNone(local_rescue(self.b, candidate, first, step))

    def test_length_expansion_is_a_single_task_with_protections(self):
        step = make_step(self.a, score(self.a))
        step.brief.update(count=396, minimum=800, signal=dict(length=True), allowed_ids=["s0002"])
        self.assertTrue(scene.needs_expansion(step))
        scene.expand(step, {"s0001": 2})
        self.assertEqual(step.kind, "active")
        self.assertIn("s0001", author_brief(step.brief))
        step.brief.update(count=798)
        self.assertFalse(scene.needs_expansion(step))
