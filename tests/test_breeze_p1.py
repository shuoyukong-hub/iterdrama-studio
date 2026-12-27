
"""Reference labels, design worker, breath protection and performance beats."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from emotion_arc.breeze_cast import design_prompt, profile, ranked, match, reference_line
from emotion_arc.breeze_direction import phrases
from dialogue.breeze_breath import smooth_breaths


def line(text, **extra):
    return {**dict(speaker="甲",text=text,speed=1.,emotion="neutral",intensity=.4,
                   delivery="先解释，句尾落稳",pause_after_s=.32),**extra}


class LocalCastTest(unittest.TestCase):
    def test_untagged_never_assumed_young_or_old(self):
        self.assertEqual(match({"age_band":"child"},{"name":"小宝"})[0],"unknown")
        self.assertEqual(match({"gender":"female"},{"gender":"male"})[0],"conflict")
        self.assertEqual(match({},{"age_band":"adult"})[0],"neutral")
        self.assertEqual(profile({"age_band":"20"})["age_band"],"unknown")

    def test_correct_unoccupied_first(self):
        actor = dict(age_band="child",gender="male")
        voices = {"adult":dict(name="A",age_band="adult",gender="male"),
                  "x":dict(name="X"), "kid":dict(name="Z",**actor), "used":dict(name="B",**actor)}
        self.assertEqual(ranked(actor,voices,{"used"}),["kid","used","x","adult"])

    def test_design_uses_chinese_age_without_identity_or_script(self):
        child = SimpleNamespace(age_band="child",gender="male",name="陈一",personality="把说明读出来")
        elder = {"age_band":"elderly","gender":"female"}
        self.assertIn("小男孩",design_prompt(child))
        self.assertIn("老奶奶",design_prompt(elder))
        self.assertNotIn("陈一",design_prompt(child))
        self.assertNotIn("说明",design_prompt(child))
        self.assertNotEqual(reference_line(child),reference_line(elder))

    def test_bank_backward_compatible_edits(self):
        from local_speech import VoiceBank
        with TemporaryDirectory() as tmp:
            bank = VoiceBank(tmp)
            path = Path(tmp)/"take.wav"
            sf.write(path,.1*np.sin(np.arange(24000)*.1),24000)
            key = bank.add(path,"样音","您好。",age_band="teen",gender="male",designed=True)
            bank.edit(key,"改名","您好")
            self.assertEqual(bank.entries()[key]["age_band"],"teen")
            bank.edit(key,"改名","您好",age_band="child")
            self.assertTrue(bank.entries()[key]["designed"])
            self.assertEqual(bank.entries()[key]["gender"],"male")
            with self.assertRaises(ValueError):
                bank.edit(key,"改名","您好",age_band="wrong")
            self.assertEqual(bank.entries()[key]["age_band"],"child")

    def test_worker_no_reference_and_no_automatic_binding(self):
        from services import worker
        from studio_data import save,read
        with TemporaryDirectory() as tmp, patch("dialogue.breeze.Breeze") as model:
            job=Path(tmp)/"jobs"/"test.json"
            actor=dict(age_band="elderly",gender="female",seed=7)
            save(job,dict(mode="test_design",project=actor,config={"tts_engine":"breeze"}))
            caller=model.return_value.__enter__.return_value.speak
            caller.return_value=(np.sin(np.arange(24000)*.05),{})
            worker(job)
            self.assertEqual(read(job.with_suffix(".state"))["text"],reference_line(actor))
            self.assertTrue(job.with_suffix(".wav").is_file())
            self.assertFalse((Path(tmp)/"references").exists())
            self.assertNotIn("ref",caller.call_args.kwargs)

    def test_explicit_choice_is_preserved_and_conflict_logged(self):
        from audio_drama.breeze_render import resolve_cast
        from studio_data import save
        actor = SimpleNamespace(name="甲",age_band="child",gender="male")
        story = SimpleNamespace(characters=[actor],segments=[SimpleNamespace(speaker="甲",type="dialogue")])
        with TemporaryDirectory() as tmp:
            bank=Path(tmp)/"bank.json"
            sf.write(Path(tmp)/"voice.wav",np.sin(np.arange(24000)*.05)*.1,24000)
            save(bank,{"old":dict(text="早。",audio="voice.wav",age_band="adult",gender="male")})
            log={}
            voices,_,_=resolve_cast(story,bank,{"甲":"old"},audit=log)
            self.assertEqual(voices["甲"],"old")
            self.assertEqual(log["甲"]["status"],"conflict")


class BreathTest(unittest.TestCase):
    def setUp(self):
        from scipy.signal import butter,sosfilt
        self.rate=24000
        self.tone=.3*np.sin(np.arange(12000)*2*np.pi*234/self.rate)
        self.noise=np.random.default_rng(5).standard_normal(6000)
        self.air=sosfilt(butter(3,[800,4000],fs=self.rate,btype="band",output="sos"),self.noise)*.03
        self.gap=np.zeros(2400)
        self.sample=np.r_[self.tone,self.gap,self.air,self.gap,self.tone].astype("float32")

    def test_no_cuts_and_unchanged_words(self):
        orig=self.sample.copy()
        out,log=smooth_breaths(self.sample,line("好。知道了。"))
        self.assertEqual(len(log),1)
        self.assertLess(log[0]["rms_change_db"],-4)
        self.assertEqual(len(out),len(orig))
        np.testing.assert_array_equal(out[:14400],orig[:14400])
        np.testing.assert_array_equal(out[-14400:],orig[-14400:])
        np.testing.assert_array_equal(self.sample,orig)

    def test_keep_deliberate_breath_and_manual(self):
        for options in [dict(action="gasps"),dict(action="sighs"),dict(manual_acting=True),
                        dict(delivery="喘息"),dict(voice_scene={"state":"breathless"}),
                        dict(voice_scene={"state":"holding_tears"}),dict(speaker="narrator")]:
            self.assertEqual(smooth_breaths(self.sample,line("好了。",**options))[1],[])

    def test_voiced_interjections_fricatives_attached_or_edges_untouched(self):
        from scipy.signal import butter,sosfilt
        s=sosfilt(butter(4,6000,fs=self.rate,btype="highpass",output="sos"),self.noise)*.02
        for test in [self.tone[:6000]*.1,s]:
            samples=np.r_[self.tone,self.gap,test,self.gap,self.tone]
            self.assertEqual(smooth_breaths(samples,{})[1],[])
        for samples in [np.r_[self.tone,self.air,self.tone],self.sample[:22000],self.sample[-22000:]]:
            self.assertEqual(smooth_breaths(samples,{})[1],[])

    def test_isolated_terminal_burst_only(self):
        tiny=self.tone[:480]*.08
        x=np.r_[self.tone,self.tone,self.gap,tiny]
        out,edits=smooth_breaths(x,{})
        self.assertEqual(edits[0]["kind"],"end_burst")
        np.testing.assert_allclose(out[-480:],tiny*.1)
        np.testing.assert_array_equal(x[:24000],out[:24000])
        # A voiced ending with no intervening quiet must be untouched.
        y=np.r_[self.tone,self.tone,tiny]
        self.assertEqual(smooth_breaths(y,{})[1],[])

    def test_quiet_material_and_silence_unchanged(self):
        for x in [np.zeros(30000),self.sample*.0001,self.sample[:15]]:
            self.assertIs(smooth_breaths(x,{})[0],x)


class BeatTest(unittest.TestCase):
    text = "小王，我想先问问你那天的事情。你到会场的时候，工作人员是不是还在收拾桌子？后来为什么突然关门了？"

    def test_complete_text_and_local_intonation(self):
        text=self.text+"你得把整个过程都讲清楚，我们才能准确地弄明白大家当时究竟在做什么。"
        parts=phrases(line(text,emphasis=["收拾桌子"]))
        self.assertGreater(len(parts),1)
        self.assertEqual("".join(x["spoken"] for x in parts),text)
        self.assertTrue(all(x["text"]==text[x["start"]:x["end"]] for x in parts))
        for part in parts:
            self.assertEqual("收拾桌子" in part["instruction"],"收拾桌子" in part["text"])
        self.assertNotEqual(parts[0]["instruction"],parts[-1]["instruction"])
        self.assertEqual(parts[-1]["pause"],.32)

    def test_give_medium_turn_a_contour_without_restarting_voice(self):
        parts=phrases(line(self.text))
        self.assertEqual(len(parts),1)
        self.assertIn("问句",parts[0]["instruction"])
        msg=dict(channel="playback", state="plain",distance="normal")
        rec=phrases(line(self.text,voice_scene=msg))
        self.assertNotIn("连续的问句",rec[0]["instruction"])

    def test_manual_action_baseline_and_old_cut_points(self):
        for setting in [dict(manual_acting=True),dict(reason="保守基线"),dict(speaker="narrator"),
                        dict(action="sighs")]:
            self.assertEqual(len(phrases(line(self.text,**setting))),1)
        self.assertEqual(len(phrases(line(self.text),adaptive=False)),1)

    def test_no_cut_inside_emphasis_or_quotes(self):
        text="你有没有听清楚刚才说的“我等你。你自己过来。先别打电话。”这句原话？当时还有谁在场？"
        out=phrases(line(text))
        self.assertTrue(any("我等你。你自己过来。先别打电话。" in x["text"] for x in out))
        crossing=self.text[8:32]
        out=phrases(line(self.text,emphasis=[crossing]))
        self.assertTrue(any(crossing in x["text"] for x in out))

    def test_anchored_pause_and_action_preserved(self):
        p=phrases(line(self.text,pauses=[dict(offset=2,seconds=.42)],action="sighs",action_offset=3))
        self.assertEqual(p[0]["text"],"小王，")
        self.assertEqual(p[0]["pause"],.42)
        self.assertEqual(sum(x["spoken"].count("[叹气]")for x in p),1)

    def test_other_clause_emphasis_not_leaked(self):
        parts=phrases(line("啊？现在才知道白跑了。",delivery="先是惊讶，然后转为自嘲，重音在“啊”和“白跑”上",
                           emphasis=["啊","白跑"],pauses=[dict(offset=1,seconds=.24)]))
        self.assertEqual(parts[0]["spoken"],"啊？")
        self.assertNotIn("白跑",parts[0]["instruction"])
        self.assertNotIn("「啊」",parts[1]["instruction"])


class DesktopGapTest(unittest.TestCase):
    def test_inner_silence_is_counted_once(self):
        from local_speech import LocalRequests
        from types import SimpleNamespace
        from dialogue.breeze_mix import edges
        local=LocalRequests.__new__(LocalRequests)
        local.cfg={"tts_engine":"breeze"}
        local.model="test"
        local.endpoint="http://127.0.0.1:7860"
        local.voices={"A":{"name":"临时音色"}}
        local.bank=SimpleNamespace(path=lambda key:path)
        y=.12*np.sin(np.arange(12000)*.12)
        x=np.r_[np.zeros(1200),y,np.zeros(2160)]
        with TemporaryDirectory() as tmp, patch("dialogue.breeze.Breeze") as mock:
            from dialogue.breeze import digest
            path=Path(tmp)/"sample.wav"
            sf.write(path,y,24000)
            client=mock.return_value.__enter__.return_value
            client.model="test"
            client.speak.return_value=(x,{})
            request=dict(model="test",voice="A",reference_text="试音。",speaker="甲",text="好。知道了。",
                         reference_sha256=digest(path.read_bytes()),seed=4,cfg=2.,
                         performance=dict(pauses=[dict(offset=2,seconds=.3)]))
            result={}
            local.infer([request],result.__setitem__,lambda s:None)
            block,head,tail=edges(x)
            expected=2*len(block)+max(0,7200-head-tail)
            self.assertEqual(len(result[0]),int(np.ceil(expected*4/3)))
            self.assertEqual(client.speak.call_count,2)
