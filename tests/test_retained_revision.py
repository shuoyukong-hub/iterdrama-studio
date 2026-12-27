"""Regression tests for blinded retention and budgeted restoration."""
from copy import deepcopy
from types import SimpleNamespace
import json
from unittest import TestCase
from unittest.mock import patch

from audio_drama import retained_revision as guard, whole_revision as whole, rubric
from audio_drama.orchestrator import run_loop, release_barriers
from test_shared_rubric import texts, score, line, replies, grade, model_answers


class RetainedTests(TestCase):
    def setUp(self):
        self.a,self.b = texts()
        self.old,self.new = score(self.a),score(self.b)
        self.plan = dict(premise="剧场", hard_requirements="",
                         editor=whole._goal("让出车票", "甲承担代价", line(self.a), ["可选灵感不参与比较"]))
        self.records = [SimpleNamespace(iteration=1, story=self.a, evaluation=self.old, accepted=True)]
        self.calls = []
        self.gain = dict(reason="听到让票",before_refs=[line(self.a)],after_refs=[line(self.b)])
        self.answer = dict(checks=[],risk=dict(status="new",**self.gain),
                           edit=dict(task_status="met",net="better",**self.gain))
        self.fix = dict(salvage=True,reason="修正一次交接",defect="让票后留下",acceptance="听出让票人留下",
                        targets=[line(self.b)],before_refs=[line(self.a)],gain_refs=[line(self.b)])

    def ask(self,*winners):
        votes=iter(winners)
        def read(kind,prompt,data,validate):
            self.calls.append((kind,data))
            self.assertEqual(set(data), {"premise","character_specs","hard_requirements","X","Y"})
            self.assertNotIn("可选灵感",str(data))
            result=next(votes)
            def ref(s):
                row=data[s][0]
                return dict(segment_id=row["segment_id"],quote=row["text"])
            winner=next((t for t in ("X","Y")if data[t][0]["text"]==self.b.segments[0].text),None)
            if result=="new":result=winner
            if result=="old":result="Y" if winner=="X" else "X"
            return validate(dict(winner=result,reason="依据可听选择",x_refs=[ref("X")],y_refs=[ref("Y")]))
        return read

    def challenge(self, *answers):
        return guard.protect(self.records,self.b,self.new,self.plan,"",self.ask(*answers),"accept","通过")[0]

    def test_tie_and_doubt_do_not_transfer_title(self):
        self.assertEqual("rollback",self.challenge("equal"))
        self.assertEqual("hold",self.challenge("uncertain"))
        self.assertEqual("rollback",self.challenge("old"))

    def test_blind_win(self):
        self.assertEqual("accept",self.challenge("new"))
        self.assertEqual(self.new.revision_review["history_guard"]["status"],"replaced")

    def test_no_veto_override(self):
        self.assertEqual("rollback",guard.protect(self.records,self.b,self.new,self.plan,"",self.ask(),
                                                  "rollback","新风险")[0])
        self.assertFalse(self.calls)

    def test_prior_ineligible_still_protects_clean_facts(self):
        self.old.dimensions["voice"].score=2
        self.new.fact_audit["pending_hard_requirements"]=["不明"]
        self.assertEqual("rollback",self.challenge())
        self.assertFalse(self.calls)

    def test_no_rejected_or_unverified_champion(self):
        self.records.append(SimpleNamespace(iteration=2,accepted=False))
        self.assertEqual(guard.incumbent(self.records).iteration,1)
        self.old.fact_audit["pending_hard_requirements"]=["旧错"]
        self.assertIsNone(guard.incumbent(self.records))
        self.assertEqual("accept",self.challenge())
        self.assertEqual("first_clean",self.new.revision_review["history_guard"]["status"])

    def test_conflicting_score_gets_reversed_read(self):
        self.new.dimensions["pace"].score=2
        self.assertEqual("rollback",self.challenge("new","old"))
        self.assertEqual(self.calls[0][1]["X"],self.calls[1][1]["Y"])
        self.assertEqual("accept",self.challenge("new","new"))
        self.assertEqual(4,self.old.dimensions["pace"].score)

    def test_bad_quote_cannot_win(self):
        with self.assertRaises(ValueError):
            guard._vote(dict(winner="X",reason="好",x_refs=[line(self.a)],
                             y_refs=[dict(line(self.b),quote="没有这句")]),self.a,self.b)

    def test_patch_must_be_local_and_cover_veto(self):
        self.assertFalse(guard._triage(self.fix,self.a,self.b,[dict(after_refs=[line(self.b,2)])])["salvage"])
        for targets in [[line(self.b),line(self.b,2)],[line(self.b),line(self.b)],[]]:
            with self.assertRaises(ValueError):
                guard._triage(dict(self.fix,targets=targets),self.a,self.b,[])

    def test_no_repair_on_second_repair_or_without_gain(self):
        self.new.revision_review=whole.validate(self.answer,self.a,self.b,[])
        def fail(*args):self.fail("unexpected triage")
        def run(plan):
            return guard.rescue_step(self.a,self.b,self.old,self.new,plan,2,"",fail,"rollback","已拦")
        self.assertIsNone(run(dict(self.plan,local_rescue=True)))
        self.new.revision_review["edit"]["task_status"]="missed"
        self.assertIsNone(run(self.plan))

    def test_patch_must_keep_the_initial_gain(self):
        self.new.fact_audit["edit_plan"]=dict(self.plan,local_rescue=True)
        self.answer["risk"]=dict(status="safe",reason="无")
        self.new.revision_review=whole.validate(self.answer,self.a,self.b,[])
        self.new.revision_review["repair"]=dict(fixed=True,preserved=False,changed=["s0001"])
        self.assertEqual("rollback",whole.decide(self.a,self.b,self.old,self.new,[],release_barriers)[0])

    def test_actual_loop_rechecks_rescued_text_against_official_draft(self):
        c=deepcopy(self.b)
        c.segments[0].text="票给你。我留下值班。"
        proposal=dict(stop=False,core="让票",acceptance="听出代价",optional=[],anchor=line(self.a))
        compared=dict(checks=[],risk=dict(status="safe",reason="无"),
                      edit=dict(task_status="met",net="better",reason="让票",before_refs=[line(self.a)],after_refs=[line(c)]),
                      repair=dict(fixed=True,preserved=True,after_refs=[line(c)],reason="留下"))
        first=guard._key(c)<guard._key(self.a)
        x,y=(c,self.a) if first else (self.a,c)
        win=dict(winner="X" if first else "Y",reason="听到后果",x_refs=[line(x)],y_refs=[line(y)])
        scope=dict(fits=True, reason="只需让票人交代去留", edits=[
            dict(segment_id=self.b.segments[0].segment_id, speaker=self.b.segments[0].speaker,
                 goal="说清让票后留下", test="能听见留下值班")])
        stream=replies(self.a)+[grade(self.a),proposal]+replies(self.b)+[self.answer,self.fix,scope]
        stream+=replies(c)+[compared,grade(c),win]
        patch_reply=dict(replacements=[dict(segment_id=c.segments[0].segment_id,text=c.segments[0].text)])
        with model_answers(stream) as api,patch("audio_drama.generator.llm_chat",side_effect=[
            ("",json.dumps(self.b.as_dict())),("",json.dumps(patch_reply))])as writer:
            result=run_loop("剧场",seed_story=self.a,active_revision=True,whole_revision=True,max_iterations=3,
                evaluator_client=object(),writer_client=object(),evaluator_model="t",writer_model="t",verbose=False)
        self.assertEqual(3,len(result.iterations))
        _,staged,merged=result.iterations
        self.assertEqual(staged.evaluation.revision_review["outcome"],"rescue")
        self.assertFalse(staged.accepted)
        self.assertTrue(merged.accepted,merged.decision)
        self.assertTrue(merged.evaluation.revision_review["repair"]["preserved"])
        self.assertEqual(merged.evaluation.revision_review["history_guard"]["incumbent"],1)
        self.assertEqual(result.story.segments[0].text,c.segments[0].text)
        data=json.loads(writer.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(data["story"]["segments"][0]["text"],self.b.segments[0].text)
        self.assertEqual(2,writer.call_count)
        self.assertEqual(api.call_count+2,result.total_api_calls)
