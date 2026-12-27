"""Active editing safety and flow tests. These fixtures are never used in online runs."""
import copy
import json
import unittest
from unittest.mock import patch

from test_revision_protocol import story, ev, issue, refs, review
from audio_drama.active_revision import (validate_goal, validate_candidate, validate_verdict,
                                         edit_history, changed_evidence, repeated_draft)
from audio_drama.evaluator import verify_revision
from audio_drama.generator import refine_story, Segment
from audio_drama.orchestrator import run_loop, IterationRecord


def draft(text):
    s = story()
    s.segments[0].text = text
    return s


def goal(s):
    return dict(stop=False, feedback="让角色作出选择", axis="agency",
                acceptance_check="听出主动让票", evidence_refs=refs(s))


def comparison(a, b, outcome="improved", old=False, origin=None):
    row = review(a, b, origin=origin)
    if not old:
        row["targets"] = []
    row["editorial_review"] = dict(outcome=outcome, reason="从泛泛而谈到亲口让票",
                                    previous_refs=refs(a), candidate_refs=refs(b))
    return row


def verify(a, b, data, before=None, after=None):
    x, y = before or ev(a, score=4.6), after or ev(b, score=4.9)
    with patch("audio_drama.evaluator.llm_chat", return_value=("", json.dumps(data))):
        z = verify_revision(a, b, x, y, client=object(), model="fixture", editorial_goal=goal(a))
    return z, y


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = draft("都行。"), draft("我站着，你拿这张票。")

    def test_invalid_sources(self):
        for g in (dict(stop=0), dict(goal(self.a), axis="random"),
                  dict(goal(self.a), evidence_refs=refs(self.b)), dict(goal(self.a), feedback=" ")):
            with self.assertRaises(ValueError):
                validate_goal(g, self.a)
        with self.assertRaises(ValueError):
            validate_verdict(comparison(self.b, self.a), goal(self.a), self.a, self.b)
        self.assertTrue(validate_goal(dict(stop=True, feedback="已完成"), self.a)["stop"])

    def test_no_credit_for_unrelated_change(self):
        self.b.segments[0].text = self.a.segments[0].text
        self.b.segments[1].text = "我还有别的票。"
        z, y = verify(self.a, self.b, comparison(self.a, self.b))
        self.assertFalse(z["accepted"])
        self.assertFalse(z["editorial_review"]["changed_evidence"])
        self.assertEqual(4.6, y.overall_score)

    def test_unchanged_substring_not_evidence(self):
        a, b = draft("留下灯。我走。"), draft("留下灯。你走。")
        r = [dict(segment_id="s0001", quote="留下灯")]
        self.assertFalse(changed_evidence(a, b, r, r))

    def test_real_gain_does_not_unlock_other_grades(self):
        z, y = verify(self.a, self.b, comparison(self.a, self.b))
        self.assertEqual([], z["resolved_ids"])
        self.assertTrue(z["accepted"])
        self.assertEqual(["character_consistency"], [k for k, v in y.dimensions.items() if v.score > 4.6])
        self.assertEqual([], y.actionable_issues())

    def test_independent_harm_blocks_a_reward(self):
        for label in ("minor", "major", "critical"):
            z, _ = verify(self.a, self.b, comparison(self.a, self.b, origin="introduced"),
                          after=ev(self.b, [issue(self.b, "new", label)], 4.9))
            self.assertFalse(z["accepted"])
        for state in ("equivalent", "worse", "uncertain"):
            z, _ = verify(self.a, self.b, comparison(self.a, self.b, state))
            self.assertFalse(z["accepted"])

    def test_real_fix_can_be_kept_without_artistic_credit(self):
        old = ev(self.a, [issue(self.a)], 3.9)
        for state, accept in [("equivalent", True), ("worse", False), ("uncertain", False)]:
            z, y = verify(self.a, self.b, comparison(self.a, self.b, state, old=True), before=old)
            self.assertEqual(["old"], z["resolved_ids"])
            self.assertEqual(accept, z["accepted"])
            self.assertFalse(z["editorial_review"]["verified_gain"])

    def test_resegmentation_cannot_hide_a_cycle(self):
        b = draft(" 都，")
        b.segments.insert(1, Segment("dialogue", "甲", "行！", "new"))
        b.segments[0].segment_id = "replacement"
        self.assertEqual(1, repeated_draft(b, [IterationRecord(1, self.a, ev(self.a), "")]))
        self.assertFalse(changed_evidence(self.a, b, refs(self.a), refs(b)))

    def test_active_writer_preserves_metadata_and_allows_new_scene(self):
        b = copy.deepcopy(self.b)
        b.title = "另一个标题"
        b.characters[0].personality = "整段换设定"
        b.segments.append(Segment("narration", "narrator", "票落在手心。", "end"))
        with patch("audio_drama.generator.llm_chat", return_value=("", json.dumps(b.as_dict()))) as call:
            c, _, _ = refine_story(self.a, "梗概", phase="active", client=object(), model="fixture",
                                    feedback_delta=json.dumps(dict(editor=goal(self.a))))
        self.assertEqual(self.a.title, c.title)
        self.assertEqual(self.a.characters, c.characters)
        self.assertEqual(len(self.a.segments) + 1, len(c.segments))
        self.assertEqual(sum(len(s.text) for s in c.segments), c.word_count)
        self.assertIn("editor_feedback", json.loads(call.call_args.kwargs["messages"][1]["content"]))

    def test_dropped_speaker_core_or_cast_invalid(self):
        for b in (draft("嗯"), draft("啊"), draft("是")):
            if b.segments[0].text == "嗯":
                b.characters[0].name = "外人"
            elif b.segments[0].text == "啊":
                b.segments = [Segment("narration", "narrator", "无声。")]
            else:
                self.a.story_core = {"scenes": [{}]}
            with self.assertRaises(ValueError):
                validate_candidate(self.a, b, True)


class FlowTests(unittest.TestCase):
    def loop(self, a, evaluations, candidates, answers, **settings):
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=evaluations),
              patch("audio_drama.orchestrator.refine_story",
                    side_effect=[(c, "", "") for c in candidates]) as writer,
              patch("audio_drama.evaluator.llm_chat",
                    side_effect=[("", json.dumps(v)) for v in answers]) as api):
            result = run_loop("剧场", seed_story=a, verbose=False, evaluator_client=object(),
                              evaluator_model="fixture", **dict({"active_revision": True}, **settings))
        return result, writer, api

    def test_continue_after_ready_and_stop_without_spending_a_draft(self):
        a, b, c = draft("没事"), draft("票给你"), draft("我站着，票你拿着。")
        done = dict(stop=True, feedback="留白合适")
        result, w, api = self.loop(a, [ev(s, score=4.6) for s in (a, b, c)], [b, c],
                                   [goal(a), comparison(a, b), goal(b), comparison(b, c), done])
        self.assertIs(result.story, c)
        self.assertEqual([True, True, True], [r.accepted for r in result.iterations])
        self.assertEqual([a, b], [x.kwargs["current_story"] for x in w.call_args_list])
        self.assertEqual((2, 3, 5), (result.verification_calls, result.editorial_calls, api.call_count))
        self.assertIn("留白合适", result.stop_reason)
        self.assertEqual(2, len(edit_history(result.iterations)))

    def test_rejections_read_only_retained_story(self):
        a, b, c = draft("没事"), draft("我的票呢？"), draft("你去吧。")
        res, w, api = self.loop(a, [ev(s, score=4.6) for s in (a, b, c)], [b, c],
                                [goal(a), comparison(a, b, "worse"), goal(a),
                                 comparison(a, c, "equivalent")])
        self.assertIs(a, res.story)
        self.assertTrue(res.passed)
        self.assertEqual([a, a], [x.kwargs["current_story"] for x in w.call_args_list])
        self.assertIn("连续", res.stop_reason)
        self.assertNotIn(b.segments[0].text, w.call_args_list[-1].kwargs["feedback_delta"])
        self.assertEqual(4, api.call_count)

    def test_cycle_and_publishability_veto(self):
        a, b = draft("去吧"), draft("站票给我")
        res, _, _ = self.loop(a, [ev(s, score=4.6) for s in (a, b, a)], [b, a],
                              [goal(a), comparison(a, b), goal(b), comparison(b, a)], max_iterations=3)
        self.assertIs(res.story, b)
        self.assertIn("实质重复", res.iterations[-1].decision)
        res, _, _ = self.loop(a, [ev(a, score=4.6), ev(b, score=3.7)], [b],
                              [goal(a), comparison(a, b)], max_iterations=2)
        self.assertIs(res.story, a)
        self.assertIn("门槛", res.iterations[-1].decision)

    def test_protected_facts_override_gain(self):
        a, b = draft("没事"), draft("我提前让给你。")
        old, new = [ev(s, score=4.6) for s in (a, b)]
        new.fact_audit.update(pending_hard_requirements=["来电后交票"])
        res, _, _ = self.loop(a, [old, new], [b], [goal(a), comparison(a, b)], max_iterations=2)
        self.assertIs(res.story, a)
        self.assertIn("来电后交票", res.iterations[-1].decision)

    def test_editor_stop_does_not_override_real_issue(self):
        a, b = draft("没事"), draft("票递给你。")
        res, w, _ = self.loop(a, [ev(a, [issue(a)], 3.8), ev(b, score=4.6)], [b],
                              [dict(stop=True, feedback="足够好"), review(a, b)], max_iterations=2)
        self.assertEqual("detail", w.call_args.kwargs["phase"])
        self.assertTrue(res.iterations[-1].accepted)
        self.assertIs(res.story, b)

    def test_missing_verification_is_safe(self):
        a, b = draft("没事"), draft("新回应")
        bad = comparison(a, b)
        del bad["editorial_review"]
        res, _, api = self.loop(a, [ev(a, score=4.6), ev(b, score=4.6)], [b],
                                [goal(a), bad, bad, bad], max_iterations=2)
        self.assertFalse(res.iterations[-1].accepted)
        self.assertIs(res.story, a)
        self.assertEqual(4, api.call_count)

    def test_legacy_or_check_only_no_editor(self):
        for settings in (dict(active_revision=False), dict(revision_decision=False), dict(max_iterations=1)):
            a = draft("原文")
            res, w, api = self.loop(a, [ev(a, score=4.6)], [], [], **settings)
            self.assertEqual((0, 0, 0), (api.call_count, w.call_count, res.editorial_calls))


if __name__ == "__main__":
    unittest.main()

