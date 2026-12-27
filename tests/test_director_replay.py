"""Deterministic director regression tests. Only locally assembled model replies."""
import json
import unittest
from unittest.mock import patch

from audio_drama.generator import Segment, Story
from emotion_arc.performance_plan import (
    _director_request, _director_rows, build_performance_plan, validate_plan,
)
from emotion_arc.voice_scene import analyze, scene_rows


def script():
    # The first batch ends at 20. A speaks live at 15 and only via playback at 18.
    lines = [("乙", f"请核对第{i}张票。") for i in range(1, 29)]
    lines[9] = ("narrator", "上午九点，录音笔的红灯亮了。")
    lines[10] = ("甲", "还剩两张票。")
    lines[11] = ("narrator", "他按下停止键。")
    lines[14] = ("甲", "左边的窗户开着。")
    lines[16] = ("narrator", "录音笔里传出甲的声音。")
    lines[17] = lines[10]
    lines[18] = ("narrator", "这次声音比平时粗一点。")
    lines[20] = ("甲", "把票交给我。")
    lines[22] = ("甲", "我们走吧。")
    segments = [Segment("narration" if actor == "narrator" else "dialogue",
                        actor, text, f"s{i:04d}") for i, (actor, text) in enumerate(lines, 1)]
    story = Story("窗口", 240, [], segments)
    return story, {"甲": "a", "乙": "b", "narrator": "n"}, analyze(scene_rows(story))


def direction(index, **fields):
    proposal = dict(index=index, emotion="neutral", speed=1, intensity=.3,
                    intention="核对信息", delivery="起音放轻，句尾收住", pauses=[])
    proposal.update(fields)
    return proposal


def content(rows):
    return json.dumps({"segments": rows}, ensure_ascii=False)


class Director203Tests(unittest.TestCase):
    def setUp(self):
        self.story, self.voices, self.scenes = script()

    def run_plan(self):
        return build_performance_plan(self.story, self.voices, voice_scenes=self.scenes, client=object())

    @patch("dialogue.Voice_Prompt.llm_chat")
    def test_retry_one_invalid_pause_in_second_batch(self, chat):
        requests = []

        def reply(client, tokenizer, messages, **opts):
            req = json.loads(messages[1]["content"])
            requests.append(req)
            rows = [direction(i, reason=f"批次{len(requests)}") for i in req["requested"]]
            if len(requests) == 2:
                rows[2]["pauses"] = [dict(offset=0, seconds=.2)]
            elif len(requests) == 3:
                rows[0]["pauses"] = [dict(offset=2, seconds=.2)]
            return None, content(rows)

        chat.side_effect = reply
        plan = self.run_plan()
        validate_plan(self.story, self.voices, plan)
        self.assertEqual([r["requested"] for r in requests],
                         [list(range(1, 21)), list(range(21, 29)), [23]])
        correction = requests[2]["correction"]
        self.assertEqual([r["index"] for r in requests[2]["voice_scenes"]], [23])
        self.assertEqual([r["index"] for r in correction["accepted_context"]], [21, 22])
        self.assertEqual(requests[2]["previous_states"]["甲"]["index"], 15)
        self.assertIn("第 23 段", correction["errors"][0])
        self.assertEqual(plan[20]["state_audit"]["previous"], 15)
        self.assertEqual(plan[22]["state_audit"]["previous"], 21)
        self.assertEqual(plan[17]["replay_of"], "s0011")
        self.assertEqual(plan[22]["pauses"], [dict(offset=2, seconds=.2)])
        self.assertEqual(sum(r["reason"] == "批次2" for r in plan), 7)
        self.assertEqual([(r["speaker"],r["text"]) for r in plan],
                         [(s.speaker,s.text) for s in self.story.segments])

    @patch("dialogue.Voice_Prompt.llm_chat")
    def test_bad_repair_retries_only_the_same_row_then_stops(self, chat):
        attempts = []
        def reply(client, tokenizer, messages, **opts):
            indices = json.loads(messages[1]["content"])["requested"]
            attempts.append(indices)
            rows = [direction(i, pauses=[{"offset": 0, "seconds": .2}] if i == 5 else [])
                    for i in indices]
            return None, content(rows)
        chat.side_effect = reply
        with self.assertRaisesRegex(ValueError, "第 5 段.*未开始语音合成"):
            self.run_plan()
        self.assertEqual(attempts,[list(range(1,21)),[5],[5]])

    @patch("dialogue.Voice_Prompt.llm_chat")
    def test_missing_voice_blocked_before_request(self, chat):
        self.voices.pop("乙")
        with self.assertRaisesRegex(ValueError,"乙"):
            self.run_plan()
        chat.assert_not_called()

    def test_raw_index_metadata_and_evidence_validation(self):
        def check(rows):
            return _director_rows(content(rows), [21,22], self.story, self.voices,
                                  self.scenes, check_cues=True)
        for pair in [(True,22), (21.0,22), (22,21), (21,21), (1,2)]:
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                check([direction(i) for i in pair])
        for bad in [
            dict(event_evidence=[dict(index=23,quote="我们走吧。")]),
            dict(event_evidence=[None]), dict(event_evidence=1), dict(reason={}),
            dict(event=True),dict(intention=3),dict(action="gasps", reason=None),
            dict(pauses=[dict(offset=2,seconds=.2)]*2),
            dict(pauses=[dict(offset=len(self.story.segments[20].text),seconds=.2)]),
            dict(pauses=[dict(offset=True,seconds=.1)]),
        ]:
            with self.subTest(invalid=bad):
                valid, errors=check([direction(21,**bad),direction(22)])
                self.assertEqual(list(valid),[22])
                self.assertEqual(list(errors),[21])

    def test_no_future_replay_narrator_or_cross_cut_context(self):
        request=dict(requested=[17,18,19,20,21],
                     context=[dict(index=i,speaker=self.story.segments[i-1].speaker)
                              for i in range(17,22)],
                     voice_scenes=[dict(index=i,channel=self.scenes[i-1]["channel"],
                                        timeline={"cut": "a" if i<20 else "b"})
                                   for i in range(17,22)])
        accepted={i:direction(i) for i in (17,18,19,21)}
        retry=_director_request(request,accepted,["invalid"])
        self.assertEqual(retry["requested"],[20])
        self.assertEqual(retry["correction"]["accepted_context"],[])
        # An otherwise eligible live speaker still belongs to the previous cut.
        request["voice_scenes"][1]["channel"]="live"
        self.assertEqual(_director_request(request,accepted,["invalid"])["correction"]["accepted_context"],[])
        request["voice_scenes"][1]["channel"]="playback"
        for frame in request["voice_scenes"]:
            frame["timeline"]["cut"]="b"
        self.assertEqual(_director_request(request,accepted,["invalid"])["correction"]["accepted_context"],[])

    def test_live_recording_and_playback_boundaries(self):
        self.assertEqual(self.scenes[10]["channel"],"record")
        self.assertEqual(self.scenes[10]["capture_mode"],"incidental")
        self.assertEqual(self.scenes[14]["channel"],"live")
        self.assertEqual(self.scenes[17]["timeline"]["recorded_at"],"s0011")
        self.assertEqual(self.scenes[19]["timeline"]["time_cue"]["quote"],"上午九点")

    def test_quantity_is_not_a_clock(self):
        for text,expected in [("他把声音压低一点。",None),("比平时粗一点。",None),
                             ("中午一点，门开了。","一点"),("现在是凌晨一点。","凌晨一点"),
                             ("等到一点半。","一点半"),("墙上的钟指着一点。","一点")]:
            with self.subTest(line=text):
                scene = analyze([dict(speaker="narrator",text=text)])[0]
                stamp = scene["timeline"]["time_cue"]
                self.assertEqual(stamp and stamp["quote"], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
