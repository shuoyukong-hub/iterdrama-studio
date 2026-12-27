"""Regression cases for measured gates, evidence conflicts and script measurements."""

import copy
import unittest
from unittest.mock import patch

from audio_drama.evaluator import (
    enforce_length,
    length_bounds,
    _validate_revision_review,
)
from audio_drama.orchestrator import run_loop, _is_release_ready, _revision_blocker
from audio_drama.speakability import measure, plan_metrics
from test_revision_protocol import ev, story, issue, review


class RevisionGates(unittest.TestCase):
    def test_issue_id_collision_keeps_severe_finding(self):
        from audio_drama.evaluator import _merge_issues

        s = story()
        a = issue(s)
        b = dict(a, dimension="plot_structure", evidence="结尾与开头矛盾")
        merged = _merge_issues([a], [a, b])
        self.assertEqual(len(merged), 2)
        self.assertEqual(len({i["issue_id"] for i in merged}), 2)

    def test_exact_bounds_and_punctuation(self):
        old = story()
        n = sum(len(s.text) for s in old.segments)
        for limits in [(n, n + 2), (n - 2, n)]:
            e = ev(old, score=4.8)
            enforce_length(old, e, limits)
            self.assertTrue(_is_release_ready(e))
        self.assertEqual(length_bounds("篇幅：800–1000 字符"), (800, 1000))
        self.assertIsNone(length_bounds("约八百字"))

    def test_length_miss_is_actionable(self):
        s = story()
        e = ev(s, score=4.8)
        enforce_length(s, e, (800, 1000))
        self.assertFalse(_is_release_ready(e))
        self.assertEqual(e.revision_payload()[0]["edit"]["operation"], "structural")
        e.issues.clear()
        self.assertFalse(_is_release_ready(e))

    def test_accepted_length_cannot_regress(self):
        s = story()
        other = copy.deepcopy(s)
        other.segments[0].text = "长" * 80
        first, second = ev(s), ev(other)
        enforce_length(s, first, (1, 60))
        enforce_length(other, second, (1, 60))
        self.assertIn("篇幅", _revision_blocker(s, other, first, second))

    def test_missing_ordinary_requirement_cannot_be_credited(self):
        s = story()
        old = ev(s, [issue(s)])
        old.fact_audit["requirements"] = [
            dict(requirement="票根交给甲", issue_id="old", status="violated")
        ]
        for status in ("uncertain", "violated", None):
            candidate = ev(s)
            if status:
                candidate.fact_audit["requirements"] = [
                    dict(requirement="票根交给甲", status=status)
                ]
            result = _validate_revision_review(review(s, s), s, s, old, candidate)
            self.assertEqual(result["targets"][0]["status"], "uncertain")

    def test_new_pending_requirement_blocks_other_repair(self):
        s = story()
        other = copy.deepcopy(s)
        other.segments[0].text = "请进"
        new = ev(other)
        new.fact_audit["pending_hard_requirements"] = ["票根交给甲"]
        self.assertIn("票根交给甲", _revision_blocker(s, other, ev(s), new))

    def test_same_script_with_new_ids_rolls_back(self):
        s = story()
        new = copy.deepcopy(s)
        new.segments[0].segment_id = "replacement"
        before = ev(s, [issue(s)], 3.7)
        after = ev(new, score=4.9)
        after.revision_review = dict(valid=True, accepted=True, decision="已修复")
        with (
            patch(
                "audio_drama.orchestrator.evaluate_story", side_effect=[before, after]
            ) as grade,
            patch("audio_drama.orchestrator.refine_story", return_value=(new, "", "")),
            patch("audio_drama.orchestrator.verify_revision"),
        ):
            result = run_loop(
                "题面",
                seed_story=s,
                hard_requirements="票根交给甲",
                max_iterations=2,
                verbose=False,
            )
        self.assertIn("票根交给甲", grade.call_args.kwargs["premise"])
        self.assertFalse(result.iterations[-1].accepted)
        self.assertIs(result.story, s)
        self.assertFalse(result.passed)
        self.assertIn("speakability_metrics", after.fact_audit)


class Measurements(unittest.TestCase):
    def test_no_dialogue(self):
        s = dict(
            characters=[],
            segments=[dict(type="narration", speaker="narrator", text="夜深了。")],
        )
        m = measure(s)
        self.assertIsNone(m["p95_length"])
        self.assertIsNone(m["long_rate"])
        self.assertIsNone(m["role_coverage"])
        self.assertIsNone(plan_metrics(s, [], {}))

    def test_lengths_and_direction_markers(self):
        s = story()
        for row, text in zip(s.segments, ["甲" * 40, "乙" * 41, "（停顿）可以吗？"]):
            row.text = text
        m = measure(s)
        self.assertEqual(m["long_count"], 1)
        self.assertEqual(m["p95_length"], 41)
        self.assertEqual(m["direction_count"], 1)
        self.assertEqual(m["findings"][0]["segment_id"], s.segments[1].segment_id)
        self.assertEqual(m, measure(s.as_dict()))

    def test_unmatched_speakers_and_empty_rows(self):
        s = story().as_dict()
        for row in s["segments"]:
            row.update(speaker="乙", text="")
        m = measure(s)
        self.assertEqual((m["invalid_count"], m["empty_count"]), (3, 3))
        self.assertEqual(m["missing_roles"], ["甲"])
        self.assertEqual(m["role_coverage"], 0)

    def test_plan_alignment(self):
        s = story().as_dict()
        plan = [
            dict(row, index=i, voice="A", intensity=i / 10)
            for i, row in enumerate(s["segments"], 1)
        ]
        plan[2]["voice"] = "B"
        pm = plan_metrics(s, plan, {"甲": "A"})
        self.assertEqual(pm["voice_matches"], 2)
        self.assertEqual(pm["mean_intensity_change"], 0.1)
        plan[2]["text"] = "不同正文"
        self.assertEqual(plan_metrics(s, plan, {"甲": "A"})["aligned"], 2)
