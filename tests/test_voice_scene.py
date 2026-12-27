"""Scene, human direction and DSP regression checks. No inference required."""
from pathlib import Path
import sys
from unittest import TestCase
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from emotion_arc.voice_scene import analyze,apply_channel
from emotion_arc.breeze_direction import phrases


def pair(line, speaker="甲"):
    return [dict(segment_id="a",speaker="narrator",text=line),
            dict(segment_id="b",speaker=speaker,text="我回来了。")]


class TestScene(TestCase):
    def test_phone_and_record(self):
        self.assertEqual(analyze(pair("他点开手机，甲的声音响了起来。"))[-1]["channel"],"playback")
        self.assertEqual(analyze(pair("他对着手机，按住语音键，声音有点抖。"))[-1]["channel"],"record")
        self.assertEqual(analyze(pair("电话那头传来甲的声音。"))[-1]["channel"],"phone")
        self.assertEqual(analyze(pair("对讲机里传来甲的声音。"))[-1]["channel"],"intercom")

    def test_bound_to_actor_and_only_while_speaking(self):
        rows=pair("乙凑到甲身边，压低声音。")
        rows.append(dict(speaker="乙",text="到了。"))
        self.assertEqual([r["state"] for r in analyze(rows)],["plain"]*3)
        rows=pair("甲附耳低声说。")
        self.assertEqual(analyze(rows)[1]["state"],"hushed")
        self.assertEqual(analyze(rows)[1]["distance"],"close")
        self.assertEqual(analyze(rows,expressive=False)[1]["state"],"plain")

    def test_no_future_or_quote_or_intention(self):
        for cue in ("她没有播放录音。","他准备回放留言。","手机一直没响。",
                    "甲说：“电话那头的声音怪怪的。”","他按了按手机。"):
            self.assertEqual(analyze(pair(cue))[1]["channel"],"live")
        rows=pair("电话那头传来乙的声音。")
        rows.append(dict(speaker="乙",text="嗯。"))
        self.assertEqual(analyze(rows)[1]["channel"],"live")
        self.assertEqual(analyze(rows)[2]["channel"],"live")

    def test_override_anchors(self):
        rows=pair("他接了电话。")
        rule=dict(text="我回来了。",speaker="甲",source="a",quote="接了电话",reason="听筒远端",channel="phone")
        self.assertEqual(analyze(rows,{"b":rule})[1]["channel"],"phone")
        for delta in [dict(source="c"),dict(speaker="乙"),dict(quote="空"),dict(text="别句"),
                      dict(channel="wrong"),dict(reason=""),dict(seed=4)]:
            with self.assertRaises(ValueError):
                analyze(rows,{"b":dict(rule,**delta)})
        with self.assertRaises(ValueError):
            analyze(rows,{"a":rule})
        with self.assertRaises(ValueError):
            analyze(rows,{"unknown":rule})

    def test_scene_is_instruction_not_spoken(self):
        rows=pair("甲喘着粗气，隔着门喊。")
        row=dict(rows[1],voice_scene=analyze(rows)[1],speed=1.,emotion="neutral",
                 intensity=.3,pause_after_s=.2)
        p=phrases(row)[0]
        self.assertIn("气息急促",p["instruction"])
        self.assertIn("隔着",p["instruction"])
        self.assertEqual(row["text"],p["spoken"])

    def test_band_and_time(self):
        t=np.arange(24000)/24000
        x=(.1*np.sin(2*np.pi*1000*t)+.1*np.sin(2*np.pi*8000*t)).astype("float32")
        self.assertIs(x,apply_channel(x,analyze(pair("按住录音键。"))[1]))
        y=apply_channel(x,analyze(pair("电话那头有回应。"))[1])
        spectrum=abs(np.fft.rfft(y))
        self.assertEqual(len(x),len(y))
        self.assertLess(spectrum[8000],spectrum[1000]*.18)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(max(abs(y)),1.)


    def test_workbench_choice_is_bound_to_story_line(self):
        from types import SimpleNamespace
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"desktop"))
        from services import scene_bindings
        rows=pair("电话那头传来甲的声音。")
        story=SimpleNamespace(segments=[SimpleNamespace(**r,type="narration" if i==0 else "dialogue")
                                             for i,r in enumerate(rows)])
        self.assertEqual(scene_bindings(story,rows)[1]["channel"],"phone")
        rows[1]["scene_choice"]=dict(rows[1],channel="live")
        self.assertEqual(scene_bindings(story,rows)[1]["channel"],"live")
        rows[1]["scene_choice"]["text"]="换了一句话"
        with self.assertRaises(ValueError):
            scene_bindings(story,rows)

    def test_overrides_cannot_inject_spoken_instructions(self):
        rows=pair("她按住语音键。")
        rule=dict(text="我回来了。",speaker="甲",source="a",quote="按住语音键",
                  reason="测试备注不得进入台词或模型指令",channel="playback")
        scene=analyze(rows,{"b":rule})[1]
        p=phrases(dict(rows[1],voice_scene=scene,speed=1.,emotion="happy",
                      intensity=.5,pause_after_s=.3))[0]
        self.assertEqual(p["spoken"],rows[1]["text"])
        self.assertNotIn("测试备注",p["instruction"])
        self.assertIn("小扬声器",p["instruction"])

    def test_non_speaking_rows_are_always_live(self):
        rows=pair("他点开手机，甲的声音响了起来。")
        rows.extend([dict(segment_id="c",speaker="narrator",text="电话响了。"),
                     dict(segment_id="d",speaker="乙",text="喂。")])
        scenes=analyze(rows)
        self.assertEqual([x["channel"] for x in scenes],["live","playback","live","live"])
        self.assertEqual(scenes[1]["evidence"][0]["segment_id"],"a")


    def test_place_after_timezone_cut_and_departure(self):
        script = ["基地时间三点，他走进通信室。","他离开通信室。","家乡时间六点，他坐在床边。",
                  "基地时间七点，他回到监控屏前。","家乡时间九点，手机响起。"]
        rows = [dict(text=t,speaker="narrator") for t in script]
        locations = analyze(rows)
        self.assertEqual([r["place"] for r in locations],
                         ["通信室","","室内","通信室","室内"])
        self.assertEqual(locations[-1]["place_at"],"s0003")
        self.assertEqual(locations[-1]["channel"],"live")
