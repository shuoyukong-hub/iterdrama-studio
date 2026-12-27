import copy
import json
import unittest
from unittest.mock import patch

from test_active_revision import draft, comparison, goal
from test_revision_protocol import ev, issue, refs
from audio_drama.active_revision import validate_goal, writing_messages, assign_impact
from audio_drama.evaluator import _anchor_revision_scores, evaluate_story, PREMISE_DIMENSION_WEIGHTS
from audio_drama.orchestrator import release_barriers, run_loop
from audio_drama.revision_policy import CRAFT_AXES, changed_ids


def check_pass(s, editor=None):
    closure = dict(state_tracks=[], issues=[])
    if editor:
        closure.update(editor=editor)
    audit = dict(issues=[], requirements=[dict(requirement="剧场", status="satisfied", evidence_refs=refs(s))],
                 checks=[dict(category=c, status="consistent", evidence_refs=refs(s)) for c in
                         ("causality", "knowledge", "requirements", "speakability")],
                 knowledge_uses=[dict(speaker="甲", claim=refs(s)[0], access="personal", reason="谈自己的票")])
    grade = dict(dimensions={k:dict(score=4.6,comment="文本成立",evidence_refs=refs(s))
                             for k in PREMISE_DIMENSION_WEIGHTS},issues=[],strengths=[])
    return [closure, audit, grade]


def fresh(s):
    categories = dict.fromkeys(CRAFT_AXES, "works")
    categories["agency"] = "weak"
    return dict(goal(s), screen=categories)


class OpenEditTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = draft("我有票。"), draft("票给你。我在这儿等。")

    def test_screen_weakness_cannot_recommend_stop(self):
        g = fresh(self.a)
        self.assertEqual(validate_goal(g, self.a)["screen"]["agency"], "weak")
        for z in [dict(g, stop=True), dict(g, screen={}), dict(g, screen=dict(g["screen"], pace=1))]:
            with self.assertRaises(ValueError):
                validate_goal(z, self.a)

    def test_only_natural_language_reaches_writer(self):
        plan = dict(editor=fresh(self.a), minimum=800, maximum=1000, tasks=[
            dict(issue_id="hidden_issue", evidence="票还在甲手上", acceptance="听到乙接票",
                 edit=dict(instruction="hidden_operation"))], prior_decisions=[
            dict(kept=False, decision="未通过", risks=["乙无法听到通话"], barriers=["hidden_score"])])
        messages = writing_messages("system", self.a, "剧场", "", json.dumps(plan), False)
        request = json.loads(messages[1]["content"])
        self.assertEqual(request["character_range"], [800, 1000])
        self.assertEqual(request["actual_character_count"], sum(len(s.text)for s in self.a.segments))
        self.assertNotIn("hidden_", messages[1]["content"])
        self.assertNotIn("screen", messages[1]["content"])
        self.assertIn("听到乙接票", request["editor_feedback"])
        self.assertIn("乙无法听到通话", request["editor_feedback"])
        self.assertIsInstance(request["editor_feedback"], str)

    def test_editor_not_shown_to_fact_audit_or_scorer(self):
        answers = check_pass(self.a, fresh(self.a))
        answers[1]["next_editor"] = dict(stop=True, feedback="untrusted")
        with patch("audio_drama.evaluator.llm_chat",
                   side_effect=[("", json.dumps(x)) for x in answers]) as mock:
            result = evaluate_story(self.a, metric_profile="legacy", premise="剧场", client=object(), model="fixture",
                                    active_review=True, prepare_editor=True)
        self.assertEqual(mock.call_count,3)
        self.assertEqual(result.fact_audit["next_editor"]["axis"], "agency")
        for call in mock.call_args_list[1:]:
            query = call.kwargs["messages"][-1]["content"]
            self.assertNotIn("让角色作出选择", query)
            self.assertNotIn("next_editor", query)

    def test_missing_optional_plan_does_not_rescore(self):
        answers = check_pass(self.a, dict(stop=False))
        with patch("audio_drama.evaluator.llm_chat",
                   side_effect=[("", json.dumps(x)) for x in answers]) as mock:
            res = evaluate_story(self.a, metric_profile="legacy", premise="剧场", client=object(), model="fixture",
                                 active_review=True, prepare_editor=True)
        self.assertEqual(mock.call_count,3)
        self.assertNotIn("next_editor", res.fact_audit)
        self.assertTrue(res.fact_audit["editor_unavailable"])

    def test_ordinary_review_protocol_still_works_without_extensions(self):
        answers = check_pass(self.a)
        answers[1].pop("knowledge_uses")
        with patch("audio_drama.evaluator.llm_chat",
                   side_effect=[("", json.dumps(x)) for x in answers]) as mock:
            result = evaluate_story(self.a, metric_profile="legacy", premise="剧场", client=object(), model="fixture")
        self.assertTrue(result.passed)
        self.assertNotIn("screen", mock.call_args_list[0].kwargs["messages"][0]["content"])
        self.assertNotIn("knowledge_uses", mock.call_args_list[1].kwargs["messages"][0]["content"])

    def test_seeded_loop_counts_only_actual_calls(self):
        answers = check_pass(self.a, fresh(self.a)) + check_pass(self.b) + [comparison(self.a,self.b)]
        with (patch("audio_drama.evaluator.llm_chat",side_effect=[("",json.dumps(x)) for x in answers])as grade,
              patch("audio_drama.generator.llm_chat",return_value=("",json.dumps(self.b.as_dict())))as write):
            result = run_loop("剧场", seed_story=self.a, metric_profile="legacy", max_iterations=2, active_revision=True, verbose=False,
                              writer_client=object(), writer_model="fixture", evaluator_client=object(),
                              evaluator_model="fixture", enable_story_core=False)
        self.assertEqual(result.total_api_calls, grade.call_count+write.call_count)
        self.assertEqual((result.total_api_calls,result.verification_calls,result.editorial_calls),(8,1,0))
        self.assertEqual(result.story.segments[0].text,self.b.segments[0].text)
        self.assertTrue(result.passed)
        self.assertEqual(result.evaluation.fact_audit["edit_plan"]["editor_source"], "first_read")
        self.assertEqual(result.evaluation.fact_audit["release_decision"]["barriers"], [])

    def test_reordered_same_words_no_synthetic_grade_credit(self):
        after = copy.deepcopy(self.a)
        after.segments[0].text += "！"
        x,y = ev(self.a,score=3.4),ev(after,score=4.4)
        review = dict(resolved_ids=[],dimension_impacts=[
            dict(dimension="creativity",reason="标点",previous_refs=refs(self.a),candidate_refs=refs(after))])
        _anchor_revision_scores(self.a,after,x,y,review)
        self.assertFalse(review["credited_impacts"])
        self.assertEqual(y.dimensions["creativity"].score,3.4)

    def test_overlapping_credit_requires_fresh_changed_words(self):
        a,b = self.a,self.b
        a.segments[1].text,b.segments[1].text = "我也来。","我也来等车。"
        used=[dict(dimension="creativity",changed_ids=["s0001"])]
        changed=changed_ids(a,b)
        verbatim=dict(segment_id="s0002",quote="我也来")
        old=refs(a)+[verbatim]
        impact=dict(dimension="plot_structure", previous_refs=old,candidate_refs=refs(b)+[verbatim])
        self.assertFalse(assign_impact(a,b,impact,changed,used))
        self.assertEqual(len(used),1)
        impact["candidate_refs"] = refs(b)+[dict(segment_id="s0002",quote="等车")]
        self.assertTrue(assign_impact(a,b,impact,changed,used))
        self.assertEqual(used[1]["changed_ids"], ["s0002"])

    def test_broad_citation_can_yield_a_witness_to_a_narrower_one(self):
        a,b = self.a,self.b
        a.segments[1].text,b.segments[1].text = "老桥。","新桥。"
        old = refs(a)+[dict(segment_id="s0002",quote="老桥")]
        new = refs(b)+[dict(segment_id="s0002",quote="新桥")]
        broad = dict(dimension="plot_structure", previous_refs=old, candidate_refs=new)
        narrow = dict(dimension="dialogue_quality", previous_refs=refs(a), candidate_refs=refs(b))
        used=[]
        changed=changed_ids(a,b)
        self.assertTrue(assign_impact(a,b,broad,changed,used))
        self.assertFalse(assign_impact(a,b,dict(broad,dimension="creativity"),changed,used))
        self.assertTrue(assign_impact(a,b,narrow,changed,used,focused=True))
        self.assertEqual([t["changed_ids"] for t in used], [["s0002"],["s0001"]])
        self.assertTrue(used[-1]["focused"])
        self.assertFalse(assign_impact(a,b,dict(narrow,dimension="creativity"),changed,used))


    def test_all_barriers_visible(self):
        e = ev(self.a,[issue(self.a)],score=4.18)
        e.dimensions["logic_coherence"].score=3.8
        log = " ".join(release_barriers(e))
        for s in ["4.18","3.8","交接缺失"]:
            self.assertIn(s,log)

