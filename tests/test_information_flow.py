import copy
import unittest

from test_revision_protocol import ev, issue, story
from audio_drama.information_flow import verify_sources, validate_scope, restricted_requirements
from audio_drama.orchestrator import _is_release_ready, release_barriers
from audio_drama.revision_policy import finalize_requirement
from audio_drama.revision_step import vetoes


class InformationTests(unittest.TestCase):
    def setUp(self):
        self.s = story()
        a, b, c = self.s.segments
        a.speaker, a.text = "乙", "我在河口站下。"
        b.speaker, b.text = "甲", "到你那站要八分钟。"
        c.speaker, c.text = "乙", "是河口站。"
        self.origin = dict(segment_id="s0001", quote="河口站")
        self.claim = dict(segment_id="s0002", quote="到你那站")
        self.mention = dict(speaker="甲", claim=self.claim, access="received",
                            sources=[self.origin], reason="先听到了目的地")
        self.audit = dict(issues=[], knowledge_uses=[
            dict(speaker="乙", claim=self.origin, access="personal", reason="自己的行程"),
            self.mention])

    def test_earlier_source_passes(self):
        data = verify_sources(self.audit, self.s)
        self.assertEqual(data["pending_knowledge"], [])
        self.assertTrue(_is_release_ready(ev(self.s, score=4.6)))

    def test_no_future_or_same_sentence_source(self):
        for ref in [dict(segment_id="s0003", quote="河口站"), self.claim]:
            self.mention["sources"] = [ref]
            with self.assertRaisesRegex(ValueError, "早于"):
                verify_sources(self.audit, self.s)

    def test_actual_order_not_lexical_ids(self):
        self.s.segments[0], self.s.segments[-1] = self.s.segments[-1], self.s.segments[0]
        with self.assertRaisesRegex(ValueError, "早于"):
            verify_sources(self.audit, self.s)

    def test_misassigned_or_narrator(self):
        for speaker in ("乙", "旁白"):
            self.mention["speaker"] = speaker
            with self.assertRaisesRegex(ValueError, "自己"):
                verify_sources(self.audit, self.s)
        self.mention["speaker"] = "甲"
        self.s.segments[1].type = "narration"
        with self.assertRaisesRegex(ValueError, "自己"):
            verify_sources(self.audit, self.s)

    def test_empty_rows_and_missing_speaker(self):
        for rows in (None, [], self.audit["knowledge_uses"][:1]):
            with self.assertRaises(ValueError):
                verify_sources(dict(issues=[], knowledge_uses=rows), self.s)

    def test_cannot_infer_from_empty_or_fake_quote(self):
        for refs in ([], [dict(self.origin, quote="南门站")]):
            self.mention.update(access="inferred", sources=refs)
            with self.assertRaises(ValueError):
                verify_sources(self.audit, self.s)

    def test_questions_are_not_assertions(self):
        self.mention.update(access="question", sources=[], reason="在向对方确认")
        self.assertFalse(verify_sources(self.audit, self.s)["pending_knowledge"])

    def test_missing_requires_major_with_same_evidence(self):
        self.mention.update(access="missing", issue_id="old", sources=[])
        for fake in [[], [issue(self.s, severity="minor")], [dict(issue(self.s), evidence_refs=[self.origin])]]:
            self.audit["issues"] = fake
            with self.assertRaisesRegex(ValueError, "重大"):
                verify_sources(self.audit, self.s)
        self.audit["issues"] = [issue(self.s)]
        self.assertEqual(verify_sources(self.audit, self.s)["knowledge_uses"][-1]["issue_id"], "old")

    def test_pending_blocks_but_does_not_manufacture_a_confirmed_issue(self):
        self.mention.update(access="uncertain", sources=[], reason="未交代通话能否被甲听见")
        candidate = copy.deepcopy(self.s)
        candidate.segments[2].text = "就是河口站啊。"
        a, b = ev(self.s, score=4.6), ev(candidate, score=4.9)
        b.fact_audit = verify_sources(self.audit, candidate)
        self.assertFalse(_is_release_ready(b))
        self.assertFalse(b.actionable_issues())
        self.assertIn("甲", release_barriers(b)[0])
        self.assertTrue(any("信息来源" in r for r in vetoes(self.s, candidate, a, b)))
        a.fact_audit = copy.deepcopy(b.fact_audit)
        self.assertFalse(vetoes(self.s, candidate, a, b))
        self.assertFalse(_is_release_ready(a))

    def test_restriction_is_not_a_verb_whitelist_or_a_classifier(self):
        phrases = ["只保管录音笔", "仅转述口令", "掌柜只看了账本", "不得越过红线", "只能问一次"]
        other = ["两只琴盒，另一只在柜中", "只有听到口令才可动", "只要照常即可"]
        self.assertEqual(restricted_requirements(phrases + other), phrases)

    def test_explicit_scope_label_with_detail_retains_evidence_and_status(self):
        clause = "骑手只传纸条"
        for aspect in ("范围限制", "范围限制：未告知原因", "范围限制: 只传递且原封不动"):
            part = dict(aspect=aspect, status="violated", evidence_refs=[self.origin], issue_id="scope")
            row = dict(requirement=clause, parts=[part])
            validate_scope(dict(requirements=[row]), [clause])
            self.assertEqual(part["status"], "violated")
            self.assertEqual(part["evidence_refs"], [self.origin])
            self.assertEqual(part["aspect"], aspect)

    def test_unrelated_or_blank_scope_label_cannot_satisfy_check(self):
        clause = "骑手只传纸条"
        for label in ("范围限制：", "范围限制:   ", "无范围限制", "范围限制未查", "只传递", None):
            row = dict(requirement=clause, parts=[dict(aspect=label)])
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate_scope(dict(requirements=[row]), [clause])

    def test_annotated_scope_cannot_fill_another_requirement(self):
        part = dict(aspect="范围限制：本人只传递")
        row = dict(requirement="骑手只传递", parts=[part])
        with self.assertRaises(ValueError):
            validate_scope(dict(requirements=[row]), ["骑手只传递", "老板不得开信"])
        with self.assertRaises(ValueError):
            validate_scope(dict(requirements=[row, dict(requirement="骑手只传递", parts=[])]), ["骑手只传递"])

    def test_scope_is_checked_separately_from_correct_action(self):
        clause = "录音师只帮忙定位，整理员亲耳听到后改名"
        self.assertEqual(restricted_requirements(["只有接到电话才可开门", clause]), [clause])
        requirement = dict(requirement=clause, status="satisfied", evidence_refs=[self.claim],
                           parts=[dict(aspect="完成", status="satisfied", evidence_refs=[self.claim])])
        with self.assertRaisesRegex(ValueError, "范围限制"):
            validate_scope(dict(requirements=[requirement]), [clause])
        requirement["parts"].append(dict(aspect="范围限制", status="violated", issue_id="scope",
                                         evidence_refs=[self.origin]))
        finalize_requirement(requirement, self.s)
        validate_scope(dict(requirements=[requirement]), [clause])
        self.assertEqual(requirement["status"], "violated")
        self.assertEqual(requirement["issue_id"], "scope")

