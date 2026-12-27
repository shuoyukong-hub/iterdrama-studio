from __future__ import annotations

import unittest
from unittest.mock import patch

from audio_drama.evaluator import (
    DIMENSION_WEIGHTS,
    DimensionScore,
    Evaluation,
    EvaluationIssue,
    _parse_evaluation,
)
from audio_drama.generator import (
    CharacterSpec,
    Segment,
    Story,
    _preserve_untouched_segments,
)
from audio_drama.orchestrator import run_loop


def make_story(label: str) -> Story:
    character = CharacterSpec(
        name="甲",
        aliases=["甲"],
        gender="unknown",
        age_band="adult",
        personality="冷静",
        occupation_or_role="测试角色",
    )
    return Story(
        title=label,
        word_count=20,
        characters=[character],
        segments=[
            Segment(type="dialogue", speaker="甲", text=f"{label}-1"),
            Segment(type="dialogue", speaker="甲", text=f"{label}-2"),
            Segment(type="dialogue", speaker="甲", text=f"{label}-3"),
        ],
    )


def make_evaluation(score: float) -> Evaluation:
    dimensions = {
        key: DimensionScore(score=score, comment=key)
        for key in DIMENSION_WEIGHTS
    }
    issue = EvaluationIssue(
        severity="major",
        scope="global",
        dimension="plot_structure",
        segment_ids=[],
        evidence="冲突没有回收",
        action="补齐因果回收",
    )
    return Evaluation(
        overall_score=score,
        pass_threshold=4.5,
        dimensions=dimensions,
        critical_issues=["冲突没有回收"],
        strengths=["角色清楚"],
        prompt_delta="补齐因果回收",
        issues=[issue],
    )


class EvaluatorParsingTests(unittest.TestCase):
    def test_structured_issues_are_normalized_sorted_and_serialized(self) -> None:
        data = {
            "dimensions": {
                key: {"score": 5 if key == "creativity" else 4, "comment": key}
                for key in DIMENSION_WEIGHTS
            },
            "critical_issues": ["主线断裂"],
            "strengths": ["角色声音清楚"],
            "issues": [
                {
                    "severity": "minor",
                    "scope": "segment",
                    "dimension": "prose_quality",
                    "segment_ids": ["3", 3, -1],
                    "evidence": "重复",
                    "action": "删去重复",
                },
                {
                    "severity": "critical",
                    "scope": "global",
                    "dimension": "plot_structure",
                    "segment_ids": [],
                    "evidence": "主线断裂",
                    "action": "补齐因果",
                },
            ],
            "prompt_delta": "",
            "stop_recommended": "false",
            "confidence": 2,
        }

        result = _parse_evaluation(data, 4.0, DIMENSION_WEIGHTS)

        self.assertEqual([issue.severity for issue in result.issues], ["critical", "minor"])
        self.assertEqual(result.issues[1].segment_ids, [3])
        self.assertEqual(result.dimensions["creativity"].score, 5.0)
        self.assertIn("主线断裂", result.prompt_delta)
        self.assertEqual(result.confidence, 1.0)
        self.assertFalse(result.stop_recommended)
        self.assertIn("issues", result.as_dict())

    def test_legacy_critical_issues_become_revision_issues(self) -> None:
        data = {
            "dimensions": {
                key: {"score": 3.0, "comment": key}
                for key in DIMENSION_WEIGHTS
            },
            "critical_issues": ["对白没有角色差异"],
            "strengths": [],
            "prompt_delta": "重写关键对白",
        }

        result = _parse_evaluation(data, 4.0, DIMENSION_WEIGHTS)

        self.assertEqual(len(result.issues), 1)
        self.assertEqual(result.issues[0].severity, "critical")
        self.assertEqual(result.issues[0].action, "重写关键对白")


class RefinementTests(unittest.TestCase):
    def test_detail_revision_rejects_unmentioned_changes(self) -> None:
        current = make_story("current")
        candidate = make_story("candidate")
        with self.assertRaisesRegex(ValueError, "越界"):
            _preserve_untouched_segments(current, candidate, [{"segment_ids": [2]}], "detail")
        self.assertEqual(candidate.segments[0].text, "candidate-1")

    @patch("audio_drama.orchestrator.evaluate_story")
    @patch("audio_drama.orchestrator.refine_story")
    @patch("audio_drama.orchestrator.generate_story")
    def test_loop_rolls_back_regressions_and_stops(
        self,
        generate_mock,
        refine_mock,
        evaluate_mock,
    ) -> None:
        initial = make_story("initial")
        worse_1 = make_story("worse-1")
        worse_2 = make_story("worse-2")
        generate_mock.return_value = (initial, "", "")
        refine_mock.side_effect = [(worse_1, "", ""), (worse_2, "", "")]
        evaluate_mock.side_effect = [
            make_evaluation(3.5),
            make_evaluation(3.2),
            make_evaluation(3.1),
        ]

        result = run_loop(
            premise="测试",
            quality_threshold=4.5,
            max_iterations=5,
            min_iterations=1,
            stagnation_patience=2,
            verbose=False,
        )

        self.assertEqual(result.story.title, "initial")
        self.assertEqual(result.final_score, 3.5)
        self.assertEqual([record.accepted for record in result.iterations], [True, False, False])
        self.assertEqual(refine_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()

