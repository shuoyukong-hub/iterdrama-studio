import copy
import json
from unittest import TestCase
from unittest.mock import patch

from audio_drama.editorial_choice import consider, comparison_request
from audio_drama.orchestrator import run_loop
from audio_drama.revision_policy import ReviewBudget
from test_active_revision import draft, goal, comparison
from test_revision_protocol import ev


def pair(a, b, selected):
    payload, _ = comparison_request(a, b, "试题", "")
    after = next(t for t in "AB" if payload[t][0]["text"] == b.segments[0].text)
    side = after if selected == "new" else ("B" if after == "A" else "A")
    if selected in ("tie", "uncertain"):
        side = selected
    return dict(choice=side, reason="后半段有无重复解释", next_step="让角色自己作选择",
                **{k+"_refs": [dict(segment_id="p1", quote=payload[k][0]["text"])] for k in "AB"})


class EditorialChoiceTests(TestCase):
    def setUp(self):
        self.a, self.b = draft("我什么都知道。"), draft("你说什么来着？")
        self.x, self.y = ev(self.a, score=4.8), ev(self.b, score=4.6)
        self.y.revision_review = dict(valid=True, editorial_review=dict(verified_gain=True),
                                      repair_accepted=False, verifier_accepted=True)
        self.options = dict(premise="试题", character_specs="", vetoes=[], remaining=1,
                            prior_gains=0, client=object(), model="fixture", budget=ReviewBudget())

    def compare(self, response, **options):
        with patch("audio_drama.evaluator.llm_chat", return_value=("", json.dumps(response))) as mock:
            reason = consider(self.a, self.b, self.x, self.y, **{**self.options, **options})
        return reason, mock

    def test_masking_and_reversal(self):
        p, check = comparison_request(self.a, self.b, "试题", "")
        reversed_p, reverse = comparison_request(self.b, self.a, "试题", "")
        self.assertEqual(p, reversed_p)
        self.assertEqual(set(p), {"A", "B", "premise", "character_specs"})
        self.assertNotIn("s0001", json.dumps(p))
        ballot = pair(self.a, self.b, "new")
        self.assertEqual(check(ballot)["outcome"], "candidate")
        self.assertEqual(reverse(ballot)["outcome"], "previous")
        self.assertEqual(check(ballot)["candidate_refs"][0]["segment_id"], "s0001")

    def test_pair_references_must_be_anchored(self):
        _, check = comparison_request(self.a, self.b, "试题", "")
        response = pair(self.a, self.b, "new")
        response["B_refs"] = response["A_refs"]
        with self.assertRaises(ValueError):
            check(response)
        refs = [dict(segment_id="p2", quote=self.a.segments[1].text)]
        self.assertEqual(check(dict(response, A_refs=refs, B_refs=refs))["outcome"], "uncertain")

    def test_rejects_unsubstantiated_edit_without_changing_scores(self):
        for outcome in ("old", "tie", "uncertain", "new"):
            old = self.y.overall_score
            reason, mock = self.compare(pair(self.a, self.b, outcome), budget=ReviewBudget())
            self.assertEqual(bool(reason), outcome != "new")
            self.assertEqual(old, self.y.overall_score)
            self.assertEqual(mock.call_count, 1)
        reason, mock = self.compare({})
        self.assertIn("未确认", reason)
        self.assertEqual(mock.call_count, 2)

    def test_no_call_for_hard_veto_no_budget_or_real_repair(self):
        for options in (dict(vetoes=["新增问题"]), dict(budget=ReviewBudget(0)),
                        dict(vetoes=["已有可发布稿，候选未通过发布门槛"], remaining=0)):
            self.assertEqual(self.compare({}, **options)[1].call_count, 0)
        self.y.revision_review["repair_accepted"] = True
        self.assertEqual(self.compare({})[1].call_count, 0)
        self.assertEqual(self.options["budget"].remaining, 2)

    def test_advice_cannot_replace_a_gate(self):
        vetoes = ["已有可发布稿，候选未通过发布门槛"]
        reason, _ = self.compare(pair(self.a, self.b, "new"), vetoes=vetoes)
        self.assertEqual(reason, "")
        self.assertTrue(self.y.revision_review["comparison"]["advisory_only"])
        self.assertEqual(vetoes, ["已有可发布稿，候选未通过发布门槛"])

    def test_loop_holds_previous_on_global_loss(self):
        self.x.fact_audit["next_editor"] = goal(self.a)
        answers = [comparison(self.a, self.b), pair(self.a, self.b, "old")]
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=[self.x, self.y]),
              patch("audio_drama.orchestrator.refine_story", return_value=(self.b, "", "")),
              patch("audio_drama.evaluator.llm_chat", side_effect=[("", json.dumps(x)) for x in answers])):
            res = run_loop("试题", seed_story=self.a, verbose=False, evaluator_client=object(),
                           evaluator_model="fixture", max_iterations=2, active_revision=True)
        self.assertIs(res.story, self.a)
        self.assertIn("全篇比较", res.iterations[-1].decision)
        self.assertTrue(self.y.revision_review["verifier_accepted"])
        self.assertFalse(self.y.revision_review["accepted"])
        self.assertEqual((res.followup_calls, res.editorial_calls, res.total_api_calls), (1, 0, 9))

    def test_saved_editor_call_cannot_cannibalize_fact_checks(self):
        self.x.fact_audit["next_editor"] = goal(self.a)
        def grade(*args, **kwargs):
            if args[0] is self.a:
                used = kwargs["review_budget"]
                self.assertTrue(used.take("origin_conflict"))
                self.assertTrue(used.take("origin_conflict"))
                return self.x
            return self.y
        answers = [comparison(self.a,self.b),pair(self.a,self.b,"new")]
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=grade),
              patch("audio_drama.orchestrator.refine_story",return_value=(self.b,"","")),
              patch("audio_drama.evaluator.llm_chat",side_effect=[("",json.dumps(x)) for x in answers])):
            res = run_loop("试题", seed_story=self.a, verbose=False, evaluator_client=object(),
                           evaluator_model="fixture", max_iterations=2, active_revision=True)
        self.assertIs(res.story, self.b)
        self.assertEqual(res.followup_calls, 3)
        self.assertEqual(res.evaluation.fact_audit["followups"],
                         ["origin_conflict","origin_conflict","editorial_comparison"])

    def test_second_dispute_opens_one_retry_from_safe_base(self):
        a, b, c, d = self.a, self.b, draft("别急。"), draft("我听你的。")
        self.x.fact_audit["next_editor"] = goal(a)
        answers = [comparison(a, b, "equivalent"), goal(a), comparison(a, c), pair(a, c, "new"),
                   goal(a), comparison(a, d)]
        evaluations = [self.x, self.y, ev(c, score=3.8), ev(d, score=4.8)]
        notified = []
        with (patch("audio_drama.orchestrator.evaluate_story", side_effect=evaluations),
              patch("audio_drama.orchestrator.refine_story",
                    side_effect=[(s,"","") for s in (b,c,d)]) as writer,
              patch("audio_drama.evaluator.llm_chat", side_effect=[("", json.dumps(x)) for x in answers])):
            res = run_loop("试题", seed_story=a, verbose=False, evaluator_client=object(),
                           evaluator_model="fixture", max_iterations=4, active_revision=True,
                           on_iteration=lambda it: notified.append(copy.deepcopy(it.evaluation.revision_review)))
        self.assertIs(res.story, d)
        self.assertEqual([r.accepted for r in res.iterations], [True, False, False, True])
        self.assertTrue(notified[2]["retry_inside_budget"])
        self.assertEqual([m.kwargs["current_story"] for m in writer.call_args_list], [a, a, a])
        self.assertIn("让角色自己作选择", writer.call_args_list[-1].kwargs["feedback_delta"])
        self.assertEqual(res.followup_calls, 1)

