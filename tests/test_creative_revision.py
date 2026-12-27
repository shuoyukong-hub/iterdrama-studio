"""Borderline reads, attributed evidence and length planning in whole-script mode."""
from copy import deepcopy
from unittest import TestCase
import json

from audio_drama import whole_revision as w, whole_adjudication as review, rubric
from audio_drama.orchestrator import release_barriers, run_loop
from test_shared_rubric import texts, score, grade, line, replies, model_answers


class CreativeTests(TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.old, self.new = score(self.a), score(self.b)
        self.task = dict(premise="剧场", hard_requirements="甲亲自让票")
        self.ev = dict(reason="甲让出车票", before_refs=[line(self.a)], after_refs=[line(self.b)])
        self.data = dict(checks=[], risk=dict(status="safe", reason="无"),
                         edit=dict(task_status="met", net="better", **self.ev))
        self.calls = []

    def api(self, *results):
        stream = iter(results)
        def ask(kind, prompt, payload, validate):
            self.calls.append((kind, payload))
            return validate(deepcopy(next(stream)))
        return ask

    def settle(self, answers, checks=()):
        self.new.revision_review = w.validate(self.data, self.a, self.b, checks)
        review.settle(self.a, self.b, self.old, self.new, self.task, "", self.api(dict(answers=answers)))
        return w.decide(self.a, self.b, self.old, self.new, [], release_barriers)[0]

    def test_interior_band_and_narrow_ranges(self):
        self.assertIsNone(w.length_budget("场景", "", 5))
        for low, high in ((800,1000),(600,750),(499,500),(666,666),(2,7)):
            b = w.length_budget("", f"篇幅 {low}–{high} 字", 799)
            self.assertTrue(low <= b["plan_low"] <= b["aim"] <= b["plan_high"] <= high)
            self.assertEqual(799 + b["delta"], b["aim"])

    def test_direction_no_scores_and_count_follows_current_body(self):
        self.old.fact_audit["quality_evidence"]["agency"]["counter"] = "人物没有自己选择"
        with model_answers([dict(stop=False, core="留出票根", acceptance="听出谁拿到票", anchor=line(self.a), optional=[])]) as editor:
            step = w.plan(self.a,self.old,[],premise="篇幅 800–1000 字",cast="",hard="",client=object(),model="t")
        request = json.loads(editor.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(request["pass_type"], "首改")
        self.assertIn("人物没有自己选择",str(request["listening_notes"]))
        self.assertNotIn("score",str(request))
        msg = w.messages("剧",self.a,"",step.brief,False)
        self.assertIn("890–930",msg[0]["content"])
        self.assertEqual(json.loads(msg[1]["content"])["length_budget"]["current"],
                         sum(len(s.text) for s in self.a.segments))

    def test_evidence_can_resolve_materiality(self):
        self.data["risk"] = dict(status="uncertain", **self.ev)
        self.assertEqual("accept", self.settle([dict(id="risk", status="safe", **self.ev)]))
        self.assertEqual("uncertain", self.new.revision_review["risk"]["first_read"]["status"])
        self.assertNotIn("edit", self.calls[0][1])

    def test_newly_confirmed_doubt_and_unclear_doubt(self):
        for verdict, outcome in [("new","rollback"),("uncertain","hold")]:
            self.data["risk"] = dict(status="uncertain", **self.ev)
            self.assertEqual(outcome, self.settle([dict(id="risk", status=verdict, **self.ev)]))

    def test_definite_new_problem_no_appeal(self):
        self.data["risk"] = dict(status="new", **self.ev)
        self.assertEqual("rollback", self.settle([]))
        self.assertFalse(self.calls)

    def test_cannot_clear_length_violation(self):
        self.data["risk"] = dict(status="uncertain", **self.ev)
        self.new.fact_audit["character_check"] = dict(in_range=False, minimum=10, maximum=20, count=200)
        self.assertEqual("rollback", self.settle([]))
        self.assertFalse(self.calls)

    def test_no_appeal_with_missing_or_false_evidence(self):
        self.data["risk"] = dict(status="uncertain", **self.ev)
        for answers in ([], [dict(id="risk",status="safe",reason="好")],
                        [dict(id="risk", status="incidental", **self.ev)]):
            with self.assertRaises(ValueError):
                self.settle(answers)

    def test_unresolved_claim_requires_earlier_source(self):
        self.new.fact_audit["pending_knowledge"] = [dict(reason="来源？",speaker="甲",
                                                          claim=line(self.b,1),access="uncertain")]
        row = dict(id="K0",status="safe",sources=[line(self.b,2)],**self.ev)
        row["after_refs"] = [line(self.b,1)]
        with self.assertRaises(ValueError):
            self.settle([row])
        row["sources"] = [line(self.b)]
        self.assertEqual("accept", self.settle([row]))
        self.assertIn("resolved_knowledge",self.new.fact_audit)

    def test_unimportant_requires_context(self):
        self.new.fact_audit["pending_knowledge"] = [dict(reason="来源？",speaker="甲",
                                                          claim=line(self.b),access="uncertain")]
        row = dict(id="K0",status="incidental",**self.ev)
        with self.assertRaises(ValueError):
            self.settle([row])
        row["after_refs"] = [line(self.b),line(self.b,2)]
        self.assertEqual("accept",self.settle([row]))

    def test_old_confirmed_gap_only_permits_working_copy(self):
        clause = "甲亲自让票"
        self.old.fact_audit.update(requirements=[dict(status="satisfied",requirement=clause)],
                                  pending_hard_requirements=["另一条"])
        self.new.fact_audit.update(requirements=[dict(status="violated",requirement=clause)],edit_plan=self.task)
        self.data["checks"] = [dict(id="F1",status="existing",**self.ev)]
        checks = [dict(id="F1",text=clause)]
        self.assertEqual("accept", self.settle([dict(id="F1",status="existing",**self.ev)],checks))
        self.assertIn(clause, release_barriers(self.new))

    def test_symmetric_borderline_split_keeps_raw(self):
        for low, high in ((3,4),(4,3)):
            draft = score(self.b,agency=low)
            raw = draft.overall_score
            row = grade(self.b,agency=high)
            review.calibrate(self.b,draft,"题面","",self.api(row,row))
            self.assertEqual(draft.overall_score,raw)
            self.assertEqual(draft.passed,high==4)
            self.assertEqual(rubric.decision_scores(draft)["agency"],high)
            self.assertEqual(len(draft.fact_audit["release_check"]["votes"]),3)
            self.assertNotIn("initial",self.calls[-1][1])

    def test_majority_rejects_even_if_median_passes(self):
        draft = score(self.b)
        review.calibrate(self.b,draft,"题面","",self.api(grade(self.b,agency=3),grade(self.b,pace=3)))
        self.assertEqual(rubric.decision_quality(draft),4.0)
        self.assertFalse(draft.passed)

    def test_unchanged_votes_do_not_inflate_scores(self):
        review.calibrate(self.b,self.new,"题面","",self.api(grade(self.b,agency=5)))
        self.assertEqual(len(self.calls),1)
        self.assertNotIn("adjudicated_scores",self.new.fact_audit)

    def test_factual_gate_or_far_from_threshold_never_gets_promotion(self):
        self.new.fact_audit.update(pending_hard_requirements=["不能发布"])
        low = score(self.b,agency=2)
        for draft in (self.new,low):
            review.calibrate(self.b,draft,"题面","",self.api())
            self.assertFalse(draft.passed)
        self.assertEqual(self.calls,[])

    def test_missing_read_fails_closed(self):
        with model_answers(replies(self.a) + [{}]*3):
            result = run_loop("剧场",seed_story=self.a,active_revision=True,whole_revision=True,
                              max_iterations=1,evaluator_client=object(),writer_client=object(),
                              evaluator_model="t",writer_model="t",verbose=False)
        self.assertFalse(result.passed)
        self.assertEqual(result.technical_events[0]["stage"], "adjudication")

    def test_measured_length_clears_only_pure_numeric_rows(self):
        row = dict(id="F1", requirement="篇幅 800–1000 字符", status="existing", **self.ev)
        mixed = dict(row, id="F2", requirement="篇幅 800–1000 字符且须亲自交票")
        self.data["checks"] = [row, mixed]
        n = sum(len(z.text) for z in self.b.segments)
        fixed = w.reconcile_length(self.data, self.a, self.b, (n,n))
        self.assertEqual(fixed["checks"][0]["status"],"fixed")
        self.assertEqual(fixed["checks"][1]["status"],"existing")
        self.assertEqual(fixed["length_corrections"]["after"],n)

    def test_new_authoritative_size_failure_does_not_clear_other_risks(self):
        n = sum(len(z.text) for z in self.a.segments)
        self.data["checks"] = [dict(id="F1",requirement="篇幅未满足要求",status="safe",**self.ev)]
        self.data["risk"] = dict(status="new", **self.ev)
        r = w.reconcile_length(self.data,self.a,self.b,(n,n))
        self.assertEqual(r["checks"][0]["status"],"new")
        self.assertEqual(r["risk"]["status"],"new")

    def test_conflicting_length_estimate_cannot_veto_valid_text(self):
        self.data["checks"] = [dict(id="F1",requirement="篇幅未满足要求",status="new",**self.ev)]
        self.data["edit"].update(net="worse",reason="新稿篇幅超过上限")
        with self.assertRaisesRegex(ValueError,"实测"):
            w.reconcile_length(self.data,self.a,self.b,(1,1000))

    def test_counted_both_in_range_old_and_new_are_safe(self):
        self.data["checks"] = [dict(id="F1",requirement="篇幅未满足要求",status="new",**self.ev)]
        self.assertEqual(w.reconcile_length(deepcopy(self.data),self.a,self.b,None),self.data)
        r=w.reconcile_length(self.data,self.a,self.b,(1,1000))
        self.assertEqual(r["checks"][0]["status"],"safe")
        self.assertEqual(r["length_corrections"]["rows"][0]["prior"],"new")
