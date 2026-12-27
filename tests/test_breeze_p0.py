
"""Breeze director, historical audio, and dialogue boundary regression cases."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from dialogue.doubao_tts import join_segments
from emotion_arc.breeze_acting import prepare_line, prepare_plan
from emotion_arc.breeze_direction import direction, phrases
from emotion_arc.performance_plan import _constrain, build_performance_plan
from emotion_arc.turn_timing import boundary, apply_timing, desktop_mix_plan
from emotion_arc.voice_scene import analyze, bind_timeline, scene_rows


def story(*turns):
    items = [SimpleNamespace(segment_id=f"s{i}", text=text, speaker=name,
                             type="narration" if name == "narrator" else "dialogue")
             for i, (name, text) in enumerate(turns, 1)]
    return SimpleNamespace(segments=items, title="过了午夜", story_core={},
                           as_dict=lambda: {"characters": []})


def line(**extra):
    return {**dict(index=1, speaker="夏平", text="爸，生日快乐！", intensity=.7, emotion="sad",
                   reason="送上祝福", speed=1., pause_after_s=.15, delivery="温暖亲切，语速适中"),
            **extra}


def frames(st, channels):
    rows = scene_rows(st)
    scenes = analyze(rows)
    for sc, channel in zip(scenes, channels, strict=True):
        sc.update(channel=channel)
    return bind_timeline(rows, scenes)


class RecordingTest(unittest.TestCase):
    def test_recording_does_not_borrow_or_replace_live_state(self):
        st = story(("夏平", "爸，生日快乐！"), ("夏平", "没接。"),
                   ("夏平", "爸，生日快乐！"), ("夏平", "还没来。"))
        scenes = frames(st, ["record", "live", "playback", "live"])
        rows = [dict(index=1, emotion="happy", delivery="带着笑意", reason="祝福"),
                dict(index=2, emotion="sad", event="没接"),
                dict(index=3, emotion="neutral"), dict(index=4, emotion="neutral")]
        states = {}
        first = _constrain(st, {"夏平":"F"}, rows[:2], states, 0, scenes)
        rest = _constrain(st, {"夏平":"F"}, rows[2:], states, 2, scenes)
        plan = prepare_plan(first+rest, scenes)
        self.assertEqual([p["emotion"] for p in plan], ["happy", "sad", "happy", "sad"])
        self.assertEqual(plan[2]["delivery"], plan[0]["delivery"])
        self.assertEqual(plan[2]["voice_scene"]["timeline"]["recorded_at"], "s1")
        self.assertIsNone(plan[2]["state_audit"]["previous"])
        self.assertEqual(plan[3]["state_audit"]["previous"], 2)
        self.assertEqual(prepare_plan(plan, scenes), plan)

    def test_unseen_source_cross_timezone(self):
        st = story(("夏平", "来不及了。"), ("narrator","北京时间上午九点，他点开留言，夏平的声音响了起来。"),
                   ("夏平", "爸，生日快乐！"), ("夏平", "这会儿能接通吗？"))
        sc = analyze(scene_rows(st))
        self.assertEqual(sc[2]["channel"], "playback")
        self.assertEqual(sc[2]["timeline"]["source"], "unknown")
        self.assertEqual(sc[2]["timeline"]["time_cue"]["quote"], "上午九点")
        self.assertIsNone(sc[2]["timeline"]["recorded_at"])
        raw = [dict(index=i+1, emotion=e) for i,e in enumerate(["sad","neutral","happy","neutral"])]
        plan = _constrain(st, {"夏平":"X","narrator":"N"}, raw, voice_scenes=sc)
        self.assertEqual(plan[2]["emotion"], "happy")
        self.assertEqual(plan[-1]["state_audit"]["reset"], "场景或时间切换")

    def test_ambiguous_source_requires_selection(self):
        st = story(*[("夏平","你好。")]*3)
        sc = frames(st, ["record","record","playback"])
        self.assertEqual(sc[-1]["timeline"]["source"], "unknown")
        sc[-1]["recording_id"] = "s2"
        bind_timeline(scene_rows(st), sc)
        self.assertEqual(sc[-1]["timeline"]["recorded_at"], "s2")

    def test_no_other_speaker_future_or_nonrecord(self):
        st = story(("甲","好。"),("乙","好。"),("乙","好。"),("乙","好。"))
        sc = frames(st, ["record","live","playback","record"])
        self.assertIsNone(sc[2]["timeline"]["recorded_at"])
        for sid in ["s1","s2","s4",""]:
            sc[2]["recording_id"] = sid
            with self.assertRaises(ValueError):
                bind_timeline(scene_rows(st), sc)

    def test_director_retries_missing_cue(self):
        st = story(("甲","再等等？"))
        sc = analyze(scene_rows(st))
        def reply(**kwargs):
            return "", json.dumps({"segments":[dict(index=1, **kwargs)]})
        with patch("dialogue.Voice_Prompt.llm_chat", side_effect=[
                reply(),reply(intention="试探",delivery="句尾轻抬")]) as chat:
            out = build_performance_plan(st, {"甲":"A"}, client=object(), voice_scenes=sc)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(out[0]["delivery"],"句尾轻抬")
        self.assertIsNone(out[0]["state_audit"]["previous"])
        self.assertIn("voice_scenes",json.loads(chat.call_args.args[2][1]["content"]))

    def test_incomplete_second_reply_uses_rules(self):
        st = story(("甲","那……周日呢？"))
        sc = analyze(scene_rows(st))
        with patch("dialogue.Voice_Prompt.llm_chat",return_value=("",'{"segments":[{"index":1}]}')):
            out = build_performance_plan(st,{"甲":"A"},client=object(),voice_scenes=sc)
        self.assertIn("规则补充演法",out[0]["acting_audit"]["notes"])
        self.assertEqual(out[0]["emphasis"],["周日"])


class ActingTest(unittest.TestCase):
    def act(self, **kw):
        return prepare_line(line(**kw), {"channel":"live","segment_id":"x","state":"plain","distance":"normal"},
                            expressive=True)

    def test_wish_conflict_and_second_pass(self):
        result = self.act()
        self.assertEqual(result["emotion"], "happy")
        self.assertEqual(result["acting_audit"]["input"]["emotion"], "sad")
        self.assertEqual(direction(result).count("语速"), 1)
        self.assertNotIn("难过",direction(result))
        self.assertEqual(prepare_line(result,result["voice_scene"],expressive=True),result)

    def test_subtext_and_negation(self):
        self.assertEqual(self.act(reason="故作开心，掩饰难过")["emotion"],"sad")
        self.assertEqual(self.act(delivery="并不开心",reason="告知",text="晚了")["emotion"],"sad")
        self.assertEqual(self.act(emotion="happy",delivery="不要低落")["emotion"],"happy")
        with self.assertRaisesRegex(ValueError,"相反"):
            self.act(delivery="开心又悲伤")

    def test_manual_and_neutral(self):
        self.assertEqual(self.act(manual_acting=True)["emotion"],"sad")
        self.assertNotIn("acting_audit",self.act(reason="保守基线"))
        edited = self.act()
        edited["delivery"]="说得坚定"
        self.assertEqual(prepare_line(edited,edited["voice_scene"],expressive=True)["delivery"],"说得坚定")

    def test_neutral_help_does_not_prompt_flatness(self):
        out = self.act(delivery="",reason="外孙着急地向外婆求助",text="外婆，没有啊！",emotion="neutral")
        self.assertNotIn("平静自然",direction(out))
        self.assertIn("急切",direction(out))
        self.assertNotIn("外孙",direction(out))
        self.assertEqual(phrases(out)[0]["spoken"],out["text"])

    def test_interjection_and_quote(self):
        for text, head in [("啊？我还在找。","啊？"),("啊？！”我还在找。","啊？！”")]:
            parts=phrases(line(text=text,pauses=[{"offset":1,"seconds":.2},{"offset":2,"seconds":.32}]))
            self.assertEqual([p["text"] for p in parts],[head,"我还在找。"])
            self.assertEqual(parts[0]["pause"],.32)

    def test_no_orphan_tail_or_auto_break(self):
        self.assertEqual(len(phrases(line(text="啊？",pauses=[{"offset":1,"seconds":.2}]))),1)
        text="嗯"*16+"？！”我还在找。"
        parts=phrases(line(text=text),limit=16)
        self.assertEqual("".join(p["text"] for p in parts),text)
        self.assertFalse(any(p["text"].startswith(("？","！","”")) for p in parts))


class TimingTest(unittest.TestCase):
    def test_floor_priority(self):
        a,b=line(text="听到了吗？"),line(speaker="乙",text="听到了。")
        self.assertEqual(boundary(a,b,.1),("answer",.36))
        self.assertEqual(boundary(a,b,.9),("answer",.9))
        self.assertEqual(boundary(a,dict(b,delivery="急切"),.1),("quick",.22))
        self.assertEqual(boundary(a,dict(b,text="那……"),.1),("hesitate",.72))
        self.assertEqual(boundary(a,dict(b,scene_id=2),.1),("transition",.95))
        self.assertEqual(boundary(a,b,.2,turn_gap=.8),("configured",.8))
        self.assertEqual(boundary(dict(a,pause_locked=True),b,.1),("manual",.1))
        self.assertEqual(boundary(a,a,.1),("same",.1))

    def test_only_end_of_turn_and_honor_override(self):
        plan=[line(),line(speaker="乙")]
        queue=[[dict(pause=.1),dict(pause=.12,pause_override=True)],[dict(pause=.2)]]
        apply_timing(plan,queue)
        self.assertNotIn("timing",queue[0][0])
        self.assertEqual(queue[0][1]["pause"],.12)
        self.assertEqual(queue[-1][0]["timing"]["kind"],"end")
        with self.assertRaises(ValueError):
            apply_timing(plan,queue,turn_gap=float("nan"))

    def test_same_targets_and_no_double_count(self):
        plan=[line(text="好吗？"),line(speaker="乙",text="行。")]
        queue=[[dict(pause=.15)] for _ in plan]
        apply_timing(plan,queue)
        records=[{},{}]
        adjusted=desktop_mix_plan(plan,records)
        self.assertEqual(queue[0][0]["timing"],records[0]["timing"])
        chunks=[np.r_[np.ones(6000),np.zeros(3200)],np.r_[np.zeros(1600),np.ones(6000)]]
        y=join_segments(chunks,adjusted,records)
        self.assertEqual(records[0]["inserted_samples"],6720)
        self.assertAlmostEqual(records[0]["timing"]["actual_s"],.36)
        self.assertEqual(len(y),sum(map(len,chunks))+6720)
        self.assertEqual(plan[0]["pause_after_s"],.15)


class ReplaySourceTest(unittest.TestCase):
    def test_recording_and_listener_have_distinct_time_evidence(self):
        st = story(("narrator","北京时间上午九点，父亲点开留言，林雪的声音响了起来。"),
                   ("林雪","爸，现在下午四点多。"))
        sc = analyze(scene_rows(st))
        frame = sc[-1]["timeline"]
        self.assertEqual(frame["speaker_time_quote"], "下午四点")
        self.assertEqual(frame["time_cue"]["quote"], "上午九点")
        self.assertIsNone(frame["recorded_at"])

    def test_recorded_take_survives_rebinding_but_manual_take_has_priority(self):
        st = story(("甲","生日快乐。"),("甲","生日快乐。"))
        sc = frames(st, ["record","playback"])
        plan = _constrain(st, {"甲":"A"}, [dict(index=1,emotion="happy"),
                          dict(index=2,emotion="sad",delivery="难过又开心")],voice_scenes=sc)
        bound = prepare_plan(plan, sc)
        self.assertEqual(bound[1]["replay_of"],"s1")
        self.assertEqual(bound[1]["emotion"],"happy")
        bound[1]["delivery"] = "坚定"
        user = prepare_plan(bound, sc)
        self.assertNotIn("replay_of",user[-1])
        self.assertEqual(user[-1]["delivery"],"坚定")

    def test_cached_playback_uses_recorded_samples(self):
        import tempfile
        from pathlib import Path
        from local_speech import LocalRequests
        from studio_data import digest, save
        from dialogue.doubao_tts import write_wav
        from emotion_arc.voice_scene import apply_channel
        import soundfile as sf

        st = story(("甲","生日快乐。"),("甲","生日快乐。"))
        scenes = frames(st, ["record","playback"])
        plan = _constrain(st, {"甲":"A"}, [dict(index=1),dict(index=2)], voice_scenes=scenes)
        plan = prepare_plan(plan,scenes)
        local = LocalRequests.__new__(LocalRequests)
        local.cfg = {"tts_engine":"breeze"}
        local.model = "test"
        local.endpoint = "http://127.0.0.1:7860"
        local.bindings = {"甲":"A"}
        local.voices = {"A":{"transcript":"参考","name":"音色"}}
        local.references = {}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cache = folder / "cache"
            cache.mkdir()
            ref = folder / "ref.wav"
            wave = np.sin(np.arange(32000)*.15).astype("float32")*.1
            write_wav(ref, wave)
            local.bank = SimpleNamespace(path=lambda key:ref)
            local.bind_replays({"plan":plan},folder)
            original, playback = map(local.make,plan)
            key = digest(original)
            self.assertEqual(playback["replay"]["source"],key)
            dest = cache / (key+".wav")
            save(dest.with_suffix(".json"),dict(status="已完成",request=original,sha256=write_wav(dest,wave)))
            with patch("dialogue.breeze.Breeze") as init, patch("dialogue.breeze.load_reference"):
                client = init.return_value.__enter__.return_value
                client.model = "test"
                result = {}
                local.infer([playback],result.__setitem__,lambda s:None)
                client.speak.assert_not_called()
                expected = apply_channel(sf.read(dest,dtype="float32")[0],scenes[-1],32000)
                np.testing.assert_allclose(result[0], expected)
                changed = dict(playback, text="改了。")
                client.speak.return_value = (wave[:24000], {})
                local.infer([changed],result.__setitem__,lambda s:None)
                self.assertEqual(client.speak.call_args.args[0],"改了。")
