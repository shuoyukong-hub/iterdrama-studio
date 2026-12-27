"""Contract tests for the whole-script editor, retention and fact dispute boundary."""
from copy import deepcopy
import json
from unittest import TestCase

from audio_drama import rubric, whole_revision as w, whole_adjudication as adjudicate
from audio_drama.orchestrator import release_barriers
from test_shared_rubric import texts, score, line, model_answers


class CoreFeedbackTests(TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.old, self.new = score(self.a), score(self.b)
        self.goal = dict(stop=False, core="表现让票的代价", acceptance="听出甲自己误了车",
                         optional=["用汽笛声收尾"], anchor=line(self.a))
        self.item = "必须甲亲自让票"
        self.plan = dict(premise="剧场", hard_requirements=self.item, editor=w._proposal(self.goal, self.a))
        self.ev = dict(reason="甲让票", before_refs=[line(self.a)], after_refs=[line(self.b)])
        self.report = dict(checks=[], risk=dict(status="safe", reason="无"),
                           edit=dict(task_status="met", net="better", **self.ev))

    def decide(self):
        return w.decide(self.a, self.b, self.old, self.new, [], release_barriers)[0]

    def test_writer_sees_optional_verifier_only_core_and_result(self):
        req = json.loads(w.messages("", self.a, "", self.plan, False)[1]["content"])
        self.assertIn("汽笛声", req["editor_feedback"])
        self.assertEqual(req["anchor"], self.goal["anchor"])
        self.report["checks"] = [dict(id="F1", status="safe", **self.ev)]
        with model_answers([self.report]) as api:
            self.new.revision_review = w.verify(self.a, self.b, self.old, self.new, self.plan, "", object(), "test")
        pair = json.loads(api.call_args.kwargs["messages"][1]["content"])
        self.assertNotIn("汽笛声", str(pair))
        for key in ("core", "acceptance"):
            self.assertIn(self.goal[key], pair["editor_feedback"])
        self.assertEqual(pair["before_count"], sum(len(x.text) for x in self.a.segments))
        self.assertEqual(pair["after_count"], sum(len(x.text) for x in self.b.segments))
        self.assertEqual(self.new.revision_review["core_review"]["status"], "met")
        self.assertEqual(self.decide(), "accept")

    def test_empty_optional_has_same_task_in_both_reads(self):
        goal = w._proposal(dict(self.goal, optional=[]), self.a)
        self.assertEqual(w.required_feedback(goal), goal["feedback"])
        self.assertEqual(w.required_feedback(dict(feedback="历史目标")), "历史目标")

    def test_reject_invalid_contract(self):
        for changes in (dict(anchor=dict(line(self.a), quote="伪引文")), dict(core=["a", "b"]),
                        dict(acceptance=" "), dict(optional=None), dict(optional=["A","B"]),
                        dict(acceptance=self.goal["core"]), dict(optional=["a\nb"]), dict(core="a"*81)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                w._proposal(dict(self.goal, **changes), self.a)

    def test_stop_despite_multiple_gaps_targets_one(self):
        self.old.fact_audit["pending_hard_requirements"] = ["第一项", "第二项"]
        with model_answers([dict(stop=True, feedback="完成")]):
            step = w.plan(self.a, self.old, [], premise="", cast="", hard="", client=object(), model="test")
        self.assertIn("第一项", step.brief["editor"]["core"])
        self.assertNotIn("第二项", step.brief["editor"]["feedback"])
        self.assertIn("第二项", release_barriers(self.old))

    def test_apply_same_fact_semantics(self):
        for prompt in (w.EDITOR, w.WRITE, w.COMPARE, adjudicate.DISPUTE, rubric.FACT_RULES):
            self.assertIn(rubric.FACT_STANDARD, prompt)

    def test_missed_core_cannot_be_replaced_by_fluency(self):
        self.report["edit"]["task_status"] = "missed"
        self.new.revision_review = w.validate(self.report, self.a, self.b, [])
        self.new.revision_review["core_review"] = dict(status="missed")
        self.assertEqual(self.decide(), "rollback")

    def test_unchanged_evidence_cannot_claim_completion(self):
        self.report["edit"]["after_refs"] = [line(self.a)]
        result = w.validate(self.report, self.a, self.a, [])
        self.assertEqual(result["edit"]["task_status"], "uncertain")

    def disagreement(self, status="violated", pair="safe", cause=None):
        self.old.fact_audit.update(requirements=[dict(requirement=self.item, status="satisfied")],
                                   pending_hard_requirements=["另有旧问题"])
        row = dict(requirement=self.item, status=status, causal_test=dict(relation=cause))
        self.new.fact_audit.update(requirements=[row], edit_plan=self.plan)
        self.report["checks"] = [dict(id="F1", status=pair, consistent_on_recheck=True, **self.ev)]
        self.new.revision_review = w.validate(self.report, self.a, self.b, [dict(id="F1", text=self.item)])

    def settle(self, status):
        def ask(kind, prompt, data, validate):
            self.assertEqual(data["questions"], [dict(id="F1", kind="fact", question=self.item)])
            return validate(dict(answers=[dict(id="F1", status=status, **self.ev)]))
        adjudicate.settle(self.a, self.b, self.old, self.new, self.plan, "", ask)

    def test_single_violation_vs_pair_needs_two_comparisons_and_blocks_publication(self):
        self.disagreement()
        self.assertEqual(self.decide(), "rollback")
        self.settle("safe")
        self.assertEqual(self.decide(), "accept")
        self.assertIn(self.item, release_barriers(self.new))

    def test_satisfied_to_uncertain_hold_if_still_uncertain(self):
        self.disagreement("uncertain")
        self.assertEqual(self.decide(), "hold")
        self.settle("uncertain")
        self.assertEqual(self.decide(), "hold")

    def test_signal_replacement_triggers_dispute_despite_label(self):
        self.disagreement("satisfied", cause="substituted")
        self.settle("new")
        self.assertEqual(self.decide(), "rollback")
        self.assertIn("F1", self.new.revision_review["introduced_severe_ids"])

    def test_confirmed_safe_never_breaks_prior_release(self):
        self.disagreement(pair="fixed")
        self.old.fact_audit["pending_hard_requirements"] = []
        self.settle("safe")
        self.assertEqual(self.decide(), "rollback")
        self.assertEqual(self.new.revision_review["checks"][0]["status"], "fixed")
