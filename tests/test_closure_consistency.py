"""Reject ungrounded claims, preserve reviewable terminal evidence and block release on conflict."""
import copy
import unittest

from test_revision_protocol import story, issue, ev, refs
from audio_drama.evaluator import _validate_closure, _merge_issues
from audio_drama.orchestrator import _is_release_ready
from audio_drama.revision_step import vetoes


class ClosureConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.s = story()
        self.flag = dict(issue(self.s), issue_class="audio_critical", audio_blocking=False)
        self.event = dict(kind="reported", state="乙说已交接",
                          evidence_refs=copy.deepcopy(self.flag["evidence_refs"]))
        self.payload = dict(issues=[self.flag], state_tracks=[
            dict(entity="钥匙", ending_status="gap", events=[self.event])])

    def test_downgrade_only_conflict_and_preserve_original(self):
        before = copy.deepcopy(self.payload)
        result = _validate_closure(self.payload, self.s)
        self.assertEqual(before, self.payload)
        track = result["state_tracks"][0]
        self.assertEqual(track["ending_status"], "uncertain")
        self.assertEqual(track["raw_ending_status"], "gap")
        self.assertEqual(track["pending_issue_ids"], ["old"])
        self.assertEqual(result["issues"][0]["status"], "uncertain")
        self.assertIs(result["classification_conflicts"][0]["issues"][0]["audio_blocking"], False)

    def test_demonstrated_audio_issue_remains_confirmed(self):
        self.flag["audio_blocking"] = True
        result = _validate_closure(self.payload, self.s)
        self.assertNotIn("classification_conflicts", result)
        self.assertEqual(result["state_tracks"][0]["ending_status"], "gap")
        self.assertEqual(result["issues"][0]["status"], "confirmed")

    def test_independent_confirmation_still_wins(self):
        self.payload["issues"].append(issue(self.s, "verified"))
        result = _validate_closure(self.payload, self.s)
        self.assertNotIn("classification_conflicts", result)
        self.assertEqual(result["state_tracks"][0]["ending_status"], "gap")
        merged = _merge_issues([issue(self.s)], result["issues"])
        self.assertEqual(merged[0]["issue_class"], "story_critical")
        self.assertEqual(merged[0]["status"], "confirmed")

    def test_no_issue_or_unrelated_issue_is_not_a_downgrade(self):
        for rows in ([], [dict(self.flag, evidence_refs=refs(self.s))],
                     [dict(self.flag, status="uncertain")]):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "缺少对应"):
                _validate_closure(dict(self.payload, issues=rows), self.s)

    def test_never_relax_quote_checks(self):
        self.event["evidence_refs"][0]["quote"] = "这段引文出自别处"
        with self.assertRaises(ValueError):
            _validate_closure(self.payload, self.s)

    def test_discard_untrusted_derived_fields_and_reject_bad_tracks(self):
        track = self.payload["state_tracks"][0]
        track.update(ending_status="supported", raw_ending_status="gap", pending_issue_ids=["forged"])
        result = _validate_closure(dict(self.payload, classification_conflicts=[{}]), self.s)
        self.assertNotIn("classification_conflicts", result)
        self.assertNotIn("pending_issue_ids", result["state_tracks"][0])
        for tracks in ([None], [dict(track, events=[None])], [dict(track, events="无")]):
            with self.subTest(tracks=tracks), self.assertRaises(ValueError):
                _validate_closure(dict(self.payload, state_tracks=tracks), self.s)

    def test_conflict_prevents_release_even_with_high_scores_and_vetoes_candidate(self):
        old = ev(self.s, [], 4.6)
        candidate = ev(self.s, [], 4.9)
        self.assertTrue(_is_release_ready(candidate))
        candidate.fact_audit["closure_check"] = _validate_closure(self.payload, self.s)
        self.assertFalse(_is_release_ready(candidate))
        changed = copy.deepcopy(self.s)
        changed.segments[0].text += "请进。"
        self.assertTrue(any("终局" in v for v in vetoes(self.s, changed, old, candidate)))
