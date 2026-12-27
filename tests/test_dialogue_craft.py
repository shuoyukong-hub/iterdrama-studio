"""Behavioral tests for spoken dialogue editing and ambiguous retention votes."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from audio_drama import dialogue_craft as craft, repair_scope, retained_revision as guard, whole_revision as whole
from test_shared_rubric import texts, score, line


class PerformanceTests(TestCase):
    def setUp(self):
        self.a, self.b = texts()
        self.old = score(self.a)
        self.new = score(self.b)
        self.plan = dict(premise="车票", hard_requirements="", editor=whole._goal(
            "听出让票的决定", "听见留守", line(self.a), []))
        self.records = [SimpleNamespace(iteration=1, story=self.a, evaluation=self.old, accepted=True)]
        self.new.revision_review["edit"] = dict(task_status="met", net="better", changed=True)
        self.log = []

    def vote(self, *answers):
        it = iter(answers)

        def ask(kind, prompt, data, validate):
            self.assertEqual(kind, "whole_compare")
            self.assertEqual(set(data), {"premise", "character_specs", "hard_requirements", "X", "Y"})
            x, y = (self.a, self.b) if data["X"][0]["text"] == self.a.segments[0].text else (self.b, self.a)
            self.log.append((x, prompt))
            choice = next(it)
            if choice in ("old", "new"):
                choice = "X" if (choice == "new") == (x is self.b) else "Y"
            return validate(dict(winner=choice, reason="听出谁留下", x_refs=[line(x)], y_refs=[line(y)]))

        return guard.protect(self.records, self.b, self.new, self.plan, "", ask, "accept", "通过。")[0]

    def test_lone_objection_needs_two_wins_to_reverse(self):
        self.assertEqual(self.vote("old", "new", "new"), "accept")
        self.assertIsNot(self.log[0][0], self.log[1][0])
        self.assertEqual(self.log[2][1], guard.TIEBREAK)
        self.assertTrue(self.new.revision_review["history_guard"]["challenged"])

    def test_repeated_objection_retains(self):
        self.assertEqual(self.vote("old", "old"), "rollback")
        self.assertEqual(len(self.log), 2)

    def test_deadlock_or_missing_evidence_never_promotes(self):
        self.assertEqual(self.vote("equal", "new", "uncertain"), "hold")
        self.assertEqual(self.vote("old", "new", "equal"), "rollback")

    def test_no_appeal_without_changed_evidence_or_met_task(self):
        for key, value in (("net", "same"), ("changed", False), ("task_status", "partial")):
            initial = dict(self.new.revision_review["edit"])
            self.new.revision_review["edit"][key] = value
            self.assertEqual(self.vote("old"), "rollback")
            self.new.revision_review["edit"] = initial
        self.assertEqual(len(self.log), 3)

    def test_cold_drop_needs_both_wins(self):
        self.new.dimensions["pace"].score = 2
        self.assertEqual(self.vote("old"), "rollback")
        self.assertEqual(self.vote("new", "old"), "rollback")
        self.assertEqual(self.vote("new", "new"), "accept")
        self.assertFalse(self.new.revision_review["history_guard"]["challenged"])

    def test_hard_fact_does_not_enter_taste_comparison(self):
        self.new.fact_audit["pending_hard_requirements"] = ["交接时刻未知"]
        self.assertEqual(self.vote(), "rollback")
        self.assertFalse(self.log)

    def test_weak_axis_and_rotation_without_grade_leak(self):
        self.old.dimensions["voice"].score = 3
        cue = craft.listening_cue(self.a, self.old, self.records)
        self.assertEqual(cue["axis"], "voice")
        self.assertNotIn("score", str(cue))
        self.assertNotIn("scene_notes", self.plan)
        self.old.dimensions["voice"].score = 4
        self.old.fact_audit["edit_plan"] = dict(scene_notes=dict(axis="dialogue"))
        self.assertEqual(craft.listening_cue(self.a, self.old, self.records)["axis"], "voice")

    def test_role_quotes_and_echo_do_not_veto(self):
        self.old.dimensions["pace"].score = 3
        self.a.segments[1].speaker = "乙"
        self.a.segments[0].text = "拿上票马上回去值班。"
        self.a.segments[1].text = "马上回去值班，你呢？"
        original = deepcopy(self.a.as_dict())
        cue = craft.listening_cue(self.a, self.old, self.records)
        self.assertEqual(len(cue["check_for_echo"]), 2)
        self.assertEqual([v["speaker"] for v in cue["voices"]], ["甲", "乙"])
        self.assertEqual(original, self.a.as_dict())

    def test_notes_go_to_writer_but_not_task_or_verifier(self):
        with patch.object(whole, "_review", return_value=self.plan["editor"]):
            step = whole.plan(self.a, self.old, self.records, premise="站台", cast="", hard="", client=None, model="t")
        writer = json.loads(whole.messages("", self.a, "", step.brief, False)[1]["content"])
        self.assertIn("voices", writer["scene_notes"])
        self.assertNotIn("scene_notes", whole.required_feedback(step.brief["editor"]))
        with patch.object(whole, "_review", return_value={}) as mock:
            whole.verify(self.a, self.b, self.old, self.new, step.brief, "", None, "t")
        self.assertNotIn("scene_notes", mock.call_args.args[1])

    def test_duel_only_rejection_can_be_local(self):
        self.new.revision_review.update(valid=True, checks=[], risk=dict(status="safe"))
        self.assertEqual("rollback", self.vote("old", "old"))
        seen = []

        def ask(kind, prompt, data, validate):
            seen.append(kind)
            self.assertTrue(data["observations"])
            return validate(dict(salvage=False, reason="需要两处修改"))

        self.assertIsNone(guard.rescue_step(self.a, self.b, self.old, self.new, self.plan, 2, "", ask,
                                            "rollback", "旧稿胜出"))
        self.assertEqual(seen, ["repair_scope"])


class ScopeTests(TestCase):
    def setUp(self):
        self.rows = [dict(segment_id="s0030", speaker="阿南"), dict(segment_id="s0031", speaker="米姐")]
        self.goal = dict(**self.rows[0], goal="说清抢在第二声前动了手", test="听见本人主动认错")
        self.names = {"阿南", "米姐"}

    def accepts(self, *items):
        return repair_scope.validate_scope(dict(fits=True, reason="仅改本人说法", edits=list(items)),
                                           self.rows[:len(items)], self.names)

    def test_outside_reply_not_allowed(self):
        for text in ("米姐也接住玩笑", "听到双方交锋", "请改s0031"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.accepts(dict(self.goal, test=text))

    def test_actor_and_id_must_match(self):
        for edit in (dict(self.goal, speaker="米姐"), dict(self.goal, segment_id="s0031")):
            with self.assertRaises(ValueError):
                self.accepts(edit)

    def test_one_person_can_request_an_answer(self):
        answer = self.accepts(dict(self.goal, test="阿南向米姐请求再试一次"))
        goal, test = repair_scope.instructions(answer)
        self.assertIn("s0030", goal)
        self.assertNotIn("s0031", test)

    def test_both_lines_authorized_as_separate_results(self):
        answer = self.accepts(self.goal, dict(**self.rows[1], goal="接住这个玩笑", test="听见米姐打趣"))
        self.assertIn("s0031（米姐）", repair_scope.instructions(answer)[1])

    def test_missing_and_rejected_contract(self):
        with self.assertRaises(ValueError):
            repair_scope.validate_scope(dict(fits=True, reason="可以", edits=[self.goal]), self.rows, self.names)
        refused = repair_scope.validate_scope(dict(fits=False, reason="必须改另一处"), self.rows, self.names)
        self.assertFalse(refused["fits"])

    def test_incomplete_patch_cannot_claim_both_changes(self):
        a, b = texts()
        prev, candidate = score(a), score(b)
        staged = deepcopy(b)
        staged.segments[0].text = "还没改"
        targets = [dict(segment_id=s.segment_id, speaker=s.speaker, text=s.text) for s in staged.segments[:2]]
        plan = dict(premise="", hard_requirements="", local_rescue=True, parent_core="让票",
                    editor=whole._goal("说清楚", "听见决定", line(a), []),
                    staged_text=targets, contract=dict(edits=targets))
        reply = dict(checks=[], risk=dict(status="safe", reason="无"),
                     edit=dict(task_status="met", net="better", reason="让票", before_refs=[line(a)], after_refs=[line(b)]),
                     repair=dict(fixed=True, preserved=True, reason="都完成了", after_refs=[line(b)]))
        with patch.object(whole, "_review", side_effect=lambda p,d,f,*args: f(reply)):
            with self.assertRaisesRegex(ValueError, "每个授权片段"):
                whole.verify(a, b, prev, candidate, plan, "", None, "t")
