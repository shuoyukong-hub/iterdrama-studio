"""A specific repaired fact must not be lost when an aggregate check finds a different old problem."""
import copy
import unittest
from test_revision_protocol import issue, story, ev, refs
from audio_drama.evaluator import _validate_revision_review, reconcile_revision_review
from audio_drama.orchestrator import _is_release_ready
from audio_drama.revision_policy import bind_actual_changes
from audio_drama.revision_step import vetoes


class IndependentRepairTests(unittest.TestCase):
    def setUp(self):
        self.x=story()
        self.y=copy.deepcopy(self.x)
        self.y.segments[0].text="到港的是两艘船。"
        self.a=refs(self.x)
        self.b=refs(self.y)
        self.c=issue(self.x)["evidence_refs"]
        fixed=dict(issue(self.x, "A"), evidence_refs=self.a)
        outstanding=issue(self.x, "B")
        # The two versions happen to use A for completely different diagnoses.
        self.old=ev(self.x, [fixed, outstanding], 4.6)
        self.new=ev(self.y, [issue(self.y, "A")], 4.6)
        self.general="故事中的人物和前因后果应当清楚"
        self.fact="到港的是两艘船"
        self.old.fact_audit.update(pending_hard_requirements=[self.fact], requirements=[
            dict(requirement=t, status="violated", issue_id="A", evidence_refs=self.a)
            for t in [self.general,self.fact]])
        self.new.fact_audit.update(pending_hard_requirements=[], requirements=[
            dict(requirement=self.general, status="violated", issue_id="A", evidence_refs=self.c),
            dict(requirement=self.fact, status="satisfied", evidence_refs=self.b)])
        self.payload=dict(targets=[
            dict(issue_id="A", status="resolved", candidate_issue_ids=[], reason="到港船只数量已明确",
                 candidate_evidence_refs=self.b),
            dict(issue_id="B", status="unresolved", candidate_issue_ids=["A"], reason="交接仍缺失",
                 candidate_evidence_refs=self.c)],
            candidate_issues=[dict(issue_id="A", origin="pre_existing", previous_evidence_refs=self.c,
                                   candidate_evidence_refs=self.c,reason="旧稿和新稿均未交接")],
            additional_regressions=[])

    def review(self):
        review=_validate_revision_review(copy.deepcopy(self.payload),self.x,self.y,self.old,self.new)
        review['selected_ids']=['A']
        bind_actual_changes(self.x,self.y,self.old,review)
        self.new.revision_review=review
        reconcile_revision_review(self.new,self.old,self.y,review)
        return review

    def blocked(self):
        v=self.review()
        self.assertFalse(v["accepted"])
        self.assertNotIn("A",v["resolved_ids"])
        self.assertNotIn("separate_risks",v["targets"][0])

    def test_independent_repair_kept_but_release_still_blocked(self):
        v=self.review()
        self.assertTrue(v["accepted"])
        self.assertFalse(vetoes(self.x,self.y,self.old,self.new))
        self.assertFalse(_is_release_ready(self.new))
        self.assertEqual(v["resolved_ids"],["A"])
        self.assertEqual(self.new.fact_audit["requirements"][0]["status"],"violated")
        self.assertEqual(v["targets"][0]["separate_risks"][0]["old_unresolved_id"],"B")
        self.assertEqual(v["targets"][1]["status"],"unresolved")

    def test_same_hard_requirement_still_violated(self):
        self.old.fact_audit["pending_hard_requirements"].append(self.general)
        self.new.fact_audit["pending_hard_requirements"].append(self.general)
        self.blocked()

    def test_no_credit_for_unchanged_text(self):
        self.y.segments[0].text=self.x.segments[0].text
        self.b[0]["quote"]=self.x.segments[0].text
        self.blocked()

    def test_unverified_origin_is_not_enough(self):
        self.payload["candidate_issues"][0]["same_risk_confirmed"]=False
        self.blocked()

    def test_other_issue_without_explicit_lineage_stays_pending(self):
        self.payload["targets"][1]["candidate_issue_ids"]=[]
        self.blocked()

    def test_do_not_waive_causal_requirements(self):
        self.old.fact_audit["requirements"][0]["causal_test"]={"relation":"substituted"}
        self.blocked()

    def test_hard_goal_omitted_in_candidate(self):
        self.new.fact_audit["requirements"].pop()
        self.blocked()

    def test_changed_remote_dependency_must_not_be_treated_as_same(self):
        self.y.segments[1].text += "后来交给谁了？"
        self.blocked()

    def test_dont_use_the_issue_id_as_proof_of_lineage(self):
        self.payload["candidate_issues"][0]["previous_evidence_refs"]=self.a
        self.payload["targets"][0]["separate_risks"]=[{"old_unresolved_id":"fabricated"}]
        self.blocked()

    def test_broad_old_check_with_an_unresolved_subcondition_remains_blocking(self):
        self.old.fact_audit["requirements"][0]["parts"]=[dict(aspect="交接",status="violated")]
        self.blocked()

    def dispute(self, alter):
        from audio_drama.revision_policy import ReviewBudget
        from audio_drama.focused_review import check_origin_disputes
        self.old.fact_audit["requirements"][0]["status"]="satisfied"
        row=dict(issue_id="A", origin="pre_existing", previous_refs=self.c,
                 candidate_refs=self.c, reason="未改动的两段都没有交代交接")
        def ask(system, body, validate):
            self.assertEqual(body["required_issue_ids"], ["A"])
            self.assertEqual(body["issues"][0]["evidence"], "交接缺失")
            self.assertIn("禁止改名", system)
            return validate(dict(checks=alter(row)))
        data=copy.deepcopy(self.payload)
        check_origin_disputes(self.x,self.y,self.old,self.new,data,ask,ReviewBudget())
        return data["candidate_issues"][0]["same_risk_confirmed"]

    def test_exact_identifier_and_diagnosis_pass_to_origin_check(self):
        self.assertTrue(self.dispute(lambda item:[item]))

    def test_unknown_duplicate_and_missing_ids_give_correct_identifiers(self):
        for alter in (lambda v: [dict(v,issue_id="A_01")],lambda v:[v,v],lambda v:[]):
            with self.subTest(label=alter),self.assertRaisesRegex(ValueError, "编号.*A"):
                self.dispute(alter)

    def test_bad_origin_has_separate_guidance(self):
        with self.assertRaisesRegex(ValueError, "pre_existing"):
            self.dispute(lambda v:[dict(v,origin="wrong")])

    def test_verification_failure_is_visible_despite_other_vetoes(self):
        self.new.revision_review={"valid":False,"error":"untrusted content"}
        self.new.fact_audit["pending_hard_requirements"]=["另一条要求"]
        reasons=vetoes(self.x,self.y,self.old,self.new)
        self.assertGreaterEqual(len(reasons),2)
        self.assertIn("核验未完成",str(reasons))
        self.assertNotIn("untrusted content",str(reasons))

    def test_multiple_causal_or_different_targets_are_not_skipped(self):
        self.old.fact_audit["requirements"].append(
            dict(requirement="鸣笛才能靠岸",status="violated",issue_id="A",evidence_refs=self.a))
        v=self.review()
        self.assertFalse(v["accepted"])
        self.assertIn("A",v["uncertain_ids"])
