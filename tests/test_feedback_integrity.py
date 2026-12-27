"""Decision paths exposed by the first live eight-axis run."""

import copy
import json
import unittest
from unittest.mock import patch

from audio_drama import rubric
from audio_drama.evaluator import _merge_issues, verify_revision
from audio_drama.information_flow import knowledge_questions, verify_knowledge_repairs
from audio_drama.literal_counts import mismatches
from audio_drama.orchestrator import run_loop
from audio_drama.quality_change import assess, calibrate, measure, risk_or_doubt
from audio_drama.revision_step import vetoes
from test_active_revision import comparison, draft
from test_open_edit import fresh
from test_shared_rubric import decision, impact, line, model_answers, replies, score, texts


class KnowledgeRepairTests(unittest.TestCase):
    def setUp(self):
        self.a = draft("借我十分钟。")
        self.a.segments[1].text = "到点了？"
        self.a.segments[2].text = "十分钟，一分不多，一分不少。"
        self.b = copy.deepcopy(self.a)
        self.b.segments[2].text = "围裙，我没带错吧？"
        self.first = score(self.a)
        self.first.fact_audit["pending_knowledge"] = [
            dict(speaker="甲", claim=line(self.a, 2), access="uncertain", sources=[line(self.a)],
                 reason="没有计时依据")
        ]
        self.questions = knowledge_questions(self.first)
        self.item = dict(question_id=next(iter(self.questions)), status="withdrawn",
                         candidate_refs=[line(self.b, 2)], reason="精确报时断言已取消")

    def check(self, after, item):
        return verify_knowledge_repairs(self.questions, [item], self.a, after)[0]

    def test_verified_removal_is_a_repair_without_severe_id(self):
        second = score(self.b)
        verdict = dict(comparison(self.a, self.b), knowledge_repairs=[self.item], dimension_impacts=[])
        with model_answers([verdict]) as api:
            review = verify_revision(self.a, self.b, self.first, second, client=object(), model="fixture")
        self.assertIn("knowledge_questions", api.call_args.kwargs["messages"][1]["content"])
        self.assertFalse(self.first.actionable_issues())
        self.assertEqual(review["resolved_ids"], [])
        self.assertTrue(review["knowledge_repairs"][0]["verified"])
        self.assertEqual(decision(self.a, self.b, self.first, second)[0], "accept")
        second.fact_audit["pending_knowledge"] = self.first.fact_audit["pending_knowledge"]
        self.assertNotEqual(decision(self.a, self.b, self.first, second)[0], "accept")

    def test_omission_or_unsupported_claims_cannot_pass(self):
        for answers in ([], [self.item, self.item], [dict(self.item, question_id="other")]):
            with self.assertRaises(ValueError):
                verify_knowledge_repairs(self.questions, answers, self.a, self.b)
        candidate = copy.deepcopy(self.b)
        candidate.segments[1].text = "十分钟！一分不多，一分不少！"
        self.assertFalse(self.check(candidate, self.item)["verified"])
        candidate.segments[1].text = "刚好十分钟！"
        self.assertFalse(self.check(candidate, dict(self.item, status="unresolved", verified=True))["verified"])

    def test_new_source_must_precede_claim_and_be_real(self):
        candidate = copy.deepcopy(self.a)
        candidate.segments[1].text = "我开了秒表，给你看读数。"
        item = dict(self.item, status="supported", claim=line(candidate, 2),
                    sources=[line(candidate, 1)], candidate_refs=[line(candidate, 2)])
        self.assertTrue(self.check(candidate, item)["verified"])
        self.assertFalse(self.check(candidate, dict(item, sources=[line(candidate)]))["verified"])
        candidate.segments.reverse()
        self.assertFalse(self.check(candidate, item)["verified"])
        candidate.segments.reverse()
        candidate.segments[2].speaker = "乙"
        self.assertFalse(self.check(candidate, item)["verified"])

    def test_removal_cannot_hide_new_danger(self):
        second = score(self.b)
        second.revision_review = dict(valid=True, accepted=True, decision="已修",
            quality_change=assess(self.a, self.b, self.first, second, []), resolved_ids=[],
            knowledge_repairs=[self.check(self.b, self.item)], introduced_severe_ids=["new"])
        self.assertEqual(decision(self.a, self.b, self.first, second)[0], "rollback")
        second.revision_review.update(introduced_severe_ids=[], knowledge_repairs=[])
        self.assertEqual(decision(self.a, self.b, self.first, second)[0], "hold")


class DecisionScoreTests(unittest.TestCase):
    def test_no_drift_after_accepting_ungraded_improvements(self):
        a, b = texts()
        first = score(a, conflict=5)
        second = score(b, conflict=5, voice=5, dialogue=5, emotion=5, pace=5)
        rows = [impact(a, b, k, sign="stable") for k in ("voice", "dialogue", "emotion", "pace")]
        change = measure(a, b, first, second, {"dimension_impacts": rows}, None, None, "", "")
        self.assertEqual(change["raw_delta"], .5)
        self.assertEqual(change["calibrated_delta"], 0)
        self.assertEqual(rubric.decision_scores(second), rubric.decision_scores(first))
        self.assertEqual(second.overall_score, 4.625)
        self.assertEqual(second.as_dict()["assessment"]["decision_quality"], 4.125)
        # One real gain after a noisy read must be measured against the accepted baseline.
        third = score(a, conflict=5, voice=5)
        x = assess(b, a, second, third, [impact(b, a, "voice")])
        calibrate(second, third, x)
        self.assertEqual(rubric.decision_quality(third), 4.25)
        self.assertEqual(x["raw_delta"], -.375)
        self.assertEqual(x["verified_delta"], .125)

    def test_duplicate_does_not_raise_final_grade(self):
        a, b = texts()
        verdict = dict(comparison(a, b), dimension_impacts=[impact(a, b), impact(a, b, "payoff")])
        with model_answers(replies(a, fresh(a)) + replies(b, agency=5, payoff=5) + [verdict]), \
                patch("audio_drama.generator.llm_chat", return_value=("", json.dumps(b.as_dict()))):
            result = run_loop("剧场", seed_story=a, active_revision=True, max_iterations=2,
                              writer_client=object(), evaluator_client=object(), enable_story_core=False,
                              writer_model="fixture", evaluator_model="fixture", verbose=False)
        self.assertTrue(result.iterations[-1].accepted)
        self.assertEqual(result.final_score, 4.125)
        self.assertEqual(result.iterations[-1].score_delta, .125)
        self.assertEqual(result.evaluation.overall_score, 4.25)
        release = result.evaluation.fact_audit["release_decision"]
        self.assertEqual((release["retained_score"], release["retained_raw_score"]), (4.125, 4.25))

    def test_gate_loss_not_silently_converted_to_pass(self):
        a, b = texts()
        first, second = score(a), score(b, audibility=3)
        change = assess(a, b, first, second, [impact(a, b, "audibility", sign="stable")])
        calibrate(first, second, change)
        self.assertTrue(change["gate_disagreement"])
        self.assertFalse(second.passed)
        self.assertEqual(risk_or_doubt(change)[0], "hold")

    def test_drift_cannot_unlock_gate(self):
        a, b = texts()
        first, second = score(a, audibility=3), score(b)
        change = assess(a, b, first, second, [impact(a, b, "audibility", sign="stable")])
        calibrate(first, second, change)
        self.assertFalse(second.passed)
        self.assertEqual(rubric.decision_scores(second)["audibility"], 3)


class LiteralFactTests(unittest.TestCase):
    def test_real_missed_count_blocks_and_can_be_repaired(self):
        a = draft("备注还写了四个字：“赶热吃，别省”。")
        b = draft("备注还写了五个字：“赶热吃，别省”。")
        old, new = score(a), score(b)
        self.assertEqual(old.overall_score, new.overall_score)
        self.assertFalse(old.passed)
        self.assertTrue(new.passed)
        finding, = old.fact_audit["literal_counts"]
        self.assertEqual((finding["declared"], finding["actual"]), (4, 5))
        self.assertEqual(len(old.actionable_issues()), 1)
        self.assertTrue(vetoes(b, a, new, old))
        reply = dict(comparison(a, b, old=True), dimension_impacts=[])
        reply["targets"][0]["issue_id"] = finding["issue_id"]
        with model_answers([reply]):
            verify_revision(a, b, old, new, client=object(), model="fixture")
        self.assertEqual(decision(a, b, old, new)[0], "accept")

    def test_count_boundaries_and_explicit_correction(self):
        for text in ('四个字：“平安，回家！”', '写了四五个字：“赶热吃，别省”。', '写3到5个字：“一路平安”。',
                     '不是四个字：“赶热吃，别省”。', '四个字：“赶热吃，别省”？',
                     '只有三个字：“A区1”。', '十一字「一二三四五六七八九十零」。'):
            with self.subTest(text=text):
                self.assertFalse(list(mismatches(draft(text))))
        for text in ('“赶热吃，别省”这4个字', '只写了两个汉字「图书馆」', '十个字：“明天见！”'):
            self.assertEqual(len(list(mismatches(draft(text)))), 1, text)
        corrected = draft("四个字：“赶热吃，别省”。")
        corrected.segments[1].text = "你数错了，五个字。"
        self.assertFalse(list(mismatches(corrected)))

    def test_same_chain_is_not_billed_twice(self):
        a, _ = texts()
        task = dict(issue_id="same", dimension="plot_structure", severity="major",
                    status="confirmed", issue_class="story_critical",
                    evidence_refs=[line(a, i) for i in range(3)],
                    edit=dict(target_ids=["s0001","s0003"]))
        prior = dict(task, evidence_refs=task["evidence_refs"][:2])
        self.assertEqual(_merge_issues([task], [prior]), [task])
        self.assertEqual(len(_merge_issues([task], [dict(prior, dimension="logic_coherence")])), 2)
