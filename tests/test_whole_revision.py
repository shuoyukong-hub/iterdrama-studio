"""Whole-script mode must use real writer and decision paths; model fixtures only here."""
import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from audio_drama import whole_revision as w
from audio_drama.orchestrator import release_barriers, run_loop
from audio_drama.active_revision import writing_messages
from test_shared_rubric import texts, score, line, replies, model_answers, grade


class WholeRevisionTests(TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.old = score(self.a)
        self.new = score(self.b)
        self.evidence = dict(before_refs=[line(self.a)], after_refs=[line(self.b)], reason="听见让票")
        self.safe = dict(status="safe", reason="没有新增")
        self.data = dict(checks=[], risk=self.safe,
                         edit=dict(task_status="met", net="better", **self.evidence))

    def evaluate(self, checks=()):
        self.new.revision_review = w.validate(self.data, self.a, self.b, checks)
        return w.decide(self.a, self.b, self.old, self.new, [], release_barriers)[0]

    def test_broad_change_allowed_and_accepted_without_score_inflation(self):
        self.assertEqual(self.evaluate(), "accept")
        self.assertEqual(self.old.overall_score, self.new.overall_score)

    def test_new_risk_and_doubt_are_distinct(self):
        for status, outcome in (("new","rollback"),("uncertain","hold")):
            self.data["risk"] = dict(status=status, **self.evidence)
            self.assertEqual(self.evaluate(), outcome)

    def test_existing_is_work_only_and_release_is_protected(self):
        self.data["checks"] = [dict(id="F1", status="existing", **self.evidence)]
        watch = [dict(id="F1",text="周四改期")]
        self.assertEqual(self.evaluate(watch), "rollback")
        self.old.fact_audit["pending_hard_requirements"] = ["周四改期"]
        self.assertEqual(self.evaluate(watch), "accept")
        self.assertIn("周四改期", release_barriers(self.new))

    def test_hard_regression_blocks_creative_gain(self):
        req = "只有第二声哨后才能交票"
        self.old.fact_audit["requirements"] = [dict(requirement=req, status="satisfied")]
        self.new.fact_audit.update(edit_plan=dict(hard_requirements=req),
                                   requirements=[dict(requirement=req, status="violated")])
        self.data["checks"] = [dict(id="F1", status="existing", **self.evidence)]
        self.assertEqual(self.evaluate([dict(id="F1",text=req)]), "rollback")

    def test_invalid_evidence_and_missed_and_duplicate_checks(self):
        check = dict(id="F1",text="试按")
        with self.assertRaises(ValueError):
            self.evaluate([check])
        self.data["checks"] = [dict(id="F1",status="safe", **self.evidence)] * 2
        with self.assertRaises(ValueError):
            self.evaluate([check])
        self.data["checks"] = []
        self.data["edit"]["before_refs"] = [line(self.b)]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_neutral_missed_and_worse_are_not_improvements(self):
        for k in ("same","worse"):
            self.data["edit"].update(net=k, task_status="missed")
            self.assertEqual(self.evaluate(), "rollback")

    def test_invalid_review_is_not_a_literary_decision(self):
        self.new.revision_review = {"valid":False}
        self.assertEqual(w.decide(self.a,self.b,self.old,self.new,[], release_barriers)[0], "technical")

    def test_no_new_length_violation(self):
        self.new.fact_audit["character_check"] = dict(in_range=False, minimum=1, maximum=13, count=100)
        self.assertEqual(self.evaluate(), "rollback")

    def test_dynamic_length_and_full_writer_context(self):
        brief = dict(whole_script=True, premise="篇幅 600–750 字",hard_requirements="第二次才交票",
                     editor=dict(feedback="调整前后两场，听出让票代价"))
        msg = writing_messages("剧",self.a,"故事","甲乙",json.dumps(brief),False)
        data = json.loads(msg[1]["content"])
        self.assertEqual(data["editor_feedback"],brief["editor"]["feedback"])
        self.assertEqual(data["hard_requirements"],brief["hard_requirements"])
        self.assertNotIn("allowed_ids", data)
        self.assertIn("600–750",msg[0]["content"])

    def test_stop_can_end_clean_script_but_not_hide_blocker(self):
        params = dict(premise="车站",cast="",hard="",client=object(),model="test")
        with model_answers([dict(stop=True,feedback="无需改写")]*2):
            self.assertTrue(w.plan(self.a,self.old,[],**params).brief["editor"]["stop"])
            self.old.fact_audit["pending_hard_requirements"]=["结尾必须交票"]
            self.assertFalse(w.plan(self.a,self.old,[],**params).brief["editor"]["stop"])

    def test_loop_rejection_never_becomes_editor_or_writer_input(self):
        c=deepcopy(self.b)
        c.segments[1].text="我去坐下一班。"
        rejection=deepcopy(self.data)
        rejection["risk"]=dict(status="new",**self.evidence)
        stream = replies(self.a) + [grade(self.a), dict(stop=False, core="当场让票", acceptance="听出谁拿到票", anchor=line(self.a), optional=[])] + replies(self.b) + [rejection]
        stream += [dict(salvage=False, reason="多处问题")]
        stream += [dict(stop=False, core="换种方式决定留下", acceptance="听出谁拿到票", anchor=line(self.a), optional=[])] + replies(c) + [self.data, grade(c)]
        from audio_drama import retained_revision as guard
        first = guard._key(c) < guard._key(self.a)
        x, y = (c, self.a) if first else (self.a, c)
        stream += [dict(winner="X" if first else "Y", reason="留下的后果清晰",
                        x_refs=[line(x,1)], y_refs=[line(y,1)])]
        actions=[]
        with model_answers(stream) as grader, patch("audio_drama.generator.llm_chat",
             side_effect=[("",json.dumps(z.as_dict()))for z in (self.b,c)])as writer:
            result=run_loop("剧场",seed_story=self.a,active_revision=True,whole_revision=True,max_iterations=3,
               evaluator_client=object(),writer_client=object(),evaluator_model="test",writer_model="test",verbose=False,
               on_iteration=lambda r:actions.append(r.accepted))
        self.assertEqual(actions,[True,False,True])
        self.assertEqual(result.story.segments[1].text,c.segments[1].text)
        msg=json.loads(writer.call_args_list[1].kwargs["messages"][1]["content"])
        self.assertEqual(msg["story"]["segments"][1]["text"],self.a.segments[1].text)
        self.assertEqual(msg["editor_feedback"], "核心任务：换种方式决定留下\n验收：听出谁拿到票")
        self.assertEqual(result.total_api_calls,grader.call_count+writer.call_count)
