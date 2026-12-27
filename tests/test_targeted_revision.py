"""Regression coverage for the real single-target queue, patch path and acceptance gates."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from audio_drama import rubric
from audio_drama.generator import refine_story
from audio_drama.information_flow import knowledge_questions
from audio_drama.orchestrator import run_loop
from audio_drama.targeted_revision import RepairQueue, carry_unchanged_questions, writer_message
from test_revision_protocol import ev, issue
from test_shared_rubric import line, score, texts, model_answers


def fault(story, index, uid, description):
    row = issue(story, uid)
    row.update(evidence=description, action="修好" + description, acceptance_check=description,
               evidence_refs=[line(story, index)])
    row["edit"]["target_ids"] = [story.segments[index].segment_id]
    return row


def evaluation(story, *items):
    grade = score(story)
    grade.issues = ev(story, list(items)).issues
    return grade


def change(i, text):
    return json.dumps({"replacements": [dict(segment_id=f"s{i:04d}", text=text)]})


class TargetedTests(unittest.TestCase):
    def setUp(self):
        self.a = texts()[0]
        self.one = fault(self.a, 0, "A", "明确转交车票")
        self.two = fault(self.a, 1, "B", "广播报出到站时间")
        self.three = fault(self.a, 2, "C", "门已经锁好")
        self.queue = RepairQueue()

    def test_dedup_preserves_distinct_goals_sharing_quote(self):
        clone = dict(self.one, issue_id="another")
        other = fault(self.a, 0, "extra-A", "写明下一班抵达的时刻")
        first = evaluation(self.a, self.one, clone, other)
        step = self.queue.choose(self.a, first)
        self.assertEqual(step.brief["duplicates"], {"A": ["another"]})
        self.assertEqual(step.brief["selected_ids"], ["A"])
        self.assertNotIn(other["action"], writer_message(self.a, step.brief, ""))
        self.queue.finish(step, self.a, False, 2)
        self.assertFalse(self.queue.protected)
        self.assertEqual(self.queue.choose(self.a, first).brief["selected_ids"], ["extra-A"])

    def test_renamed_attempt_not_reissued_and_id_reuse_allowed(self):
        step = self.queue.choose(self.a, evaluation(self.a, self.one))
        self.queue.finish(step, self.a, False, 2)
        self.assertIsNone(self.queue.choose(self.a, evaluation(self.a, dict(self.one, issue_id="Z"))))
        self.assertIsNotNone(self.queue.choose(self.a, evaluation(self.a, dict(self.two, issue_id="A"))))

    def test_length_is_separate(self):
        length = fault(self.a, 2, "measured-length", "总计800–1000字")
        first = evaluation(self.a, self.one, length, dict(length, issue_id="n", acceptance_check="字数800–1000"))
        first.fact_audit["character_check"] = dict(issue_id="measured-length", count=30, minimum=800, maximum=1000)
        step = self.queue.choose(self.a, first)
        self.assertEqual(step.brief["selected_ids"], ["A"])
        self.assertEqual(step.brief["duplicates"], {"measured-length": ["n"]})
        self.queue.finish(step, self.a, False, 2)
        self.assertIn("+770", writer_message(self.a, self.queue.choose(self.a, first).brief, ""))

    def test_outside_and_duplicate_rejected_without_mutating_source(self):
        before = deepcopy(self.a)
        duplicate = dict(segment_id="s0001", text="替换。")
        for response in (change(3, "越界"), json.dumps(dict(replacements=[duplicate, duplicate]))):
            with patch("audio_drama.generator.llm_chat", return_value=("", response)), self.assertRaises(ValueError):
                refine_story(self.a, "剧场", sparse=True, allowed_ids=["s0001"],
                             client=object(), model="test", auto_fix=False)
        self.assertEqual(self.a, before)

    def test_protected_changes_and_speaker_drift_forbidden(self):
        step = self.queue.choose(self.a, evaluation(self.a, self.one))
        b = deepcopy(self.a)
        b.segments[0].text = "这张车票给你。"
        self.queue.finish(step, b, True, 2)
        second = self.queue.choose(b, evaluation(b, self.two))
        self.assertEqual(second.brief["protected_ids"], ["s0001"])
        self.assertTrue(self.queue.vetoes(second, self.a))
        bad = deepcopy(b)
        bad.segments[1].speaker = "另一个人"
        self.assertTrue(self.queue.vetoes(second, bad))

    def test_old_knowledge_is_carried_not_cleared(self):
        old = evaluation(self.a)
        claim = line(self.a, 2)
        old.fact_audit["pending_knowledge"] = [dict(speaker="甲", claim=claim, sources=[], reason="未解释")]
        questions = knowledge_questions(old)
        uid = next(iter(questions))
        review = dict(knowledge_repairs=[dict(question_id=uid, status="unresolved", candidate_refs=[claim])])
        b = deepcopy(self.a)
        b.segments[0].text = "我把车票交给你。"
        new = evaluation(b)
        self.assertEqual(carry_unchanged_questions(self.a, b, questions, new, review, {}), [uid])
        self.assertIn("未解释", "".join(rubric.fact_barriers(new)))
        self.assertFalse(carry_unchanged_questions(self.a, b, questions, new, review, dict(question_id=uid)))
        review["knowledge_repairs"][0]["status"] = "uncertain"
        self.assertFalse(carry_unchanged_questions(self.a, b, questions, new, review, {}))
        review["knowledge_repairs"][0]["status"] = "unresolved"
        b.segments[2].text = "改了。"
        self.assertFalse(carry_unchanged_questions(self.a, b, questions, new, review, {}))

    def test_two_repairs_survive_third_rollback_and_are_not_auto_published(self):
        a = self.a
        b = deepcopy(a)
        b.segments[0].text = "这张车票给你。"
        c = deepcopy(b)
        c.segments[1].text = "现在是十点，列车到站了。"
        d = deepcopy(c)
        d.segments[2].text = "门还开着。"
        cases = [a, b, c, d]
        problems = [self.one, self.two, self.three]
        grades = [evaluation(x, *problems[i:]) for i, x in enumerate(cases[:3])]
        grades.append(evaluation(d, fault(d, 2, "C", "门已经锁好")))
        checks = []
        for i in range(3):
            old, new = cases[i:i+2]
            remaining = range(min(i + 1, 2), 3)
            checks.append(dict(
                targets=[dict(issue_id=problems[j]["issue_id"], status="unresolved" if j in remaining else "resolved",
                              reason="核对正文", candidate_evidence_refs=[line(new, j)],
                              candidate_issue_ids=[problems[j]["issue_id"]] if j in remaining else [])
                         for j in range(i, 3)],
                candidate_issues=[dict(issue_id=problems[j]["issue_id"], origin="pre_existing", reason="原有",
                                       previous_evidence_refs=[line(old, j)], candidate_evidence_refs=[line(new, j)])
                                  for j in remaining],
                dimension_impacts=[], additional_regressions=[]))
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=grades),
              model_answers(checks), patch("audio_drama.generator.llm_chat",
                  side_effect=[("", change(i+1, v.segments[i].text)) for i, v in enumerate(cases[1:])])):
            result = run_loop("剧场", seed_story=a, active_revision=True, max_iterations=5,
                              writer_client=object(), writer_model="test", evaluator_client=object(),
                              evaluator_model="test", enable_story_core=False, verbose=False)
        self.assertEqual([r.accepted for r in result.iterations], [True, True, True, False],
                         [r.evaluation.revision_review.get("error", r.decision) for r in result.iterations])
        self.assertEqual(result.story.segments, c.segments)
        self.assertEqual(result.iterations[-1].evaluation.revision_review["patch"]["base"], 3)
        self.assertFalse(result.passed)
        self.assertEqual(result.final_score, 4.0)


    def test_explicit_abstention_distinct_from_copy_and_spoken_labels(self):
        args = dict(sparse=True, allowed_ids=["s0001"], client=object(), model="fixture", auto_fix=False)
        for text in (self.a.segments[0].text, self.a.segments[0].text + "！", "甲：请拿着。",
                     "我走了。旁白：门关了。", "【待补写】"):
            with patch("audio_drama.generator.llm_chat", return_value=("", change(1, text))), self.assertRaises(ValueError):
                refine_story(self.a, "剧场", **args)
        with patch("audio_drama.generator.llm_chat", return_value=("", '{"replacements":[]}')):
            result = refine_story(self.a, "剧场", **args)
        self.assertEqual(result[0].segments, self.a.segments)

    def test_replace_does_not_authorize_narrator(self):
        self.a.segments[2].type = "narration"
        self.a.segments[2].speaker = "narrator"
        plan = self.queue.choose(self.a, ev(self.a, [self.one])).brief
        self.assertEqual(plan["allowed_ids"], ["s0001"])

    def test_retry_after_copy_can_only_replace_approved_line(self):
        with patch("audio_drama.generator.llm_chat", side_effect=[
                ("", change(1, self.a.segments[0].text)), ("", change(1, "这是车票，给你。"))
                ]) as mock:
            candidate, _, _ = refine_story(self.a, "剧场", sparse=True, allowed_ids=["s0001"],
                                           client=object(), model="fixture")
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(candidate.segments[0].text, "这是车票，给你。")
        self.assertEqual(candidate.segments[1:], self.a.segments[1:])

    def test_different_numeric_targets_do_not_merge(self):
        other = deepcopy(self.one)
        other.update(issue_id="B", acceptance_check="在站内广播中明确报出第2站的站名")
        self.one.update(acceptance_check="在站内广播中明确报出第3站的站名")
        plan = self.queue.choose(self.a, evaluation(self.a, self.one, other)).brief
        self.assertFalse(plan["duplicates"])


    def test_slot_directions_must_not_expand_scope_or_write_dialogue(self):
        from audio_drama.targeted_revision import validate_directions
        area = ["s0001", "s0002"]
        for bad in ({"s0001": "交票"}, {"s0001": "交票", "s0002": "回应", "s0003": "代写"},
                    {"s0001": "保留", "s0002": "保留"}, {"s0001": "甲：这是票。", "s0002": "回应"}):
            with self.assertRaises(ValueError):
                validate_directions(dict(directions=bad), area)
        ok = {"s0001": "交票", "s0002": "保留"}
        self.assertEqual(validate_directions(dict(directions=ok), area), ok)

    def test_slot_review_is_an_instruction_not_a_second_target(self):
        from audio_drama.targeted_revision import assign_directions
        self.one["edit"]["target_ids"] = ["s0001", "s0002"]
        step = self.queue.choose(self.a, evaluation(self.a, self.one))
        rows = {"s0001": "当面交票", "s0002": "确认收到"}
        with model_answers([dict(directions=rows)]):
            step.brief["directions"] = assign_directions(step, "", client=object(), model="test")
        self.assertEqual(step.brief["selected_ids"], ["A"])
        self.assertIn("当面交票", writer_message(self.a, step.brief, ""))
        self.assertEqual(step.source, self.a)

