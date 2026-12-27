"""Offline checks of Breeze transport, direction, caching and desktop review."""
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "desktop")]
from audio_drama.breeze_render import options_for, space_turns, resolve_cast
from dialogue import breeze, speech_review
from dialogue.breeze import Breeze
from emotion_arc.breeze_direction import phrases


def line(text="你确定吗？请你再确认一遍。"):
    return dict(speaker="甲", text=text, speed=1.08, emotion="angry",
                intensity=.8, pause_after_s=.1)


class BreezeTransport(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.signal = (np.sin(np.arange(4800)*.07)*.2).astype("float32")
        self.path = self.root/"ref.wav"
        sf.write(self.path, np.column_stack([self.signal]*2), 16000)
        self.posts = []

    def client(self, *, audio=None, rate="24000", model="v1"):
        def handle(request):
            if request.url.path == "/health":
                return httpx.Response(200, json=dict(status="ok", sample_rate=24000))
            if request.url.path == "/v1/model":
                return httpx.Response(200, json=dict(model_digest=model, max_new_tokens=1500, frame_rate=12.5))
            self.assertEqual(request.url.path, "/v1/audio/speech")
            self.posts.append(request.read())
            data = audio if audio is not None else (self.signal*32768).astype("<i2").tobytes()
            return httpx.Response(200, content=data, headers={
                "x-sample-rate":rate, "x-sample-format":"s16le", "content-type":"audio/pcm"})
        return Breeze(self.root/"cache", transport=httpx.MockTransport(handle))

    def test_reference_mono_24k_and_transcript(self):
        ref = breeze.load_reference(self.path, " 原录音 ")
        self.assertEqual(len(breeze.decode(ref.data)), 7200)
        self.assertEqual(ref.text, "原录音")
        with self.assertRaises(ValueError):
            breeze.load_reference(self.path, "  ")

    def test_local_endpoint_only(self):
        for url in ("http://127.0.0.1:7860", "http://localhost:7861", "http://[::1]:7860"):
            self.assertEqual(breeze.local_url(url).scheme, "http")
        for url in ("https://remote.example", "http://127.0.0.1:1/path", "http://user@localhost",
                    "http://localhost.evil.example", "http://0.0.0.0", "file:///tmp/test"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                breeze.local_url(url)

    def test_take_identity_and_corrupt_cache(self):
        ref = breeze.load_reference(self.path, "真实文字")
        with self.client() as client:
            def run(seed=42):
                return client.speak("正文", "稍慢", seed=seed, ref=ref)[1]
            first = run()
            self.assertFalse(first["cached"])
            self.assertTrue(run()["cached"])
            self.assertIn(b"ref_audio", self.posts[0])
            self.assertIn("真实文字".encode(), self.posts[0])
            self.assertNotEqual(first["key"], run(43)["key"])
            (self.root/"cache"/(first["key"]+".wav")).write_bytes(b"?")
            self.assertFalse(run()["cached"])
        with self.client(model="v2") as client:
            self.assertNotEqual(first["key"], run()["key"])
        self.assertEqual(len(self.posts), 4)

    def test_reject_invalid_pcm(self):
        for opts in ({"audio":b""}, {"audio":b"x"}, {"audio":bytes(9600)}, {"rate":"16000"}):
            with self.client(**opts) as client, self.assertRaises((ValueError, RuntimeError)):
                client.speak("台词", "清楚", seed=42)
        self.assertFalse(list((self.root/"cache").glob("*.wav")))

    def test_desktop_review_request(self):
        from local_speech import LocalRequests, VoiceBank, review_enabled
        from studio_data import DEFAULTS
        cfg = dict(DEFAULTS, quality_enabled=True)
        self.assertEqual(cfg["tts_engine"], "breeze")
        self.assertTrue(review_enabled(cfg))
        key = VoiceBank(self.root).add(self.path,"录音","原文")
        with patch("dialogue.breeze.Breeze", side_effect=lambda *_:self.client()):
            local = LocalRequests(cfg, self.root, {"甲":key})
            req = local.make(dict(line(), seed=2**32-1))
            self.assertEqual(req["seed"], 2**31-1)
            got = {}
            local.infer([req], got.__setitem__, lambda *_:None)
            self.assertEqual(len(got[0]), 6400)
            with self.assertRaisesRegex(RuntimeError, "模型已切换"):
                local.infer([dict(req, model="older")], got.__setitem__, lambda *_:None)


class BreezePlan(TestCase):
    def test_control_positions(self):
        row = dict(line(), pauses=[dict(offset=5, seconds=.4)], emphasis=["确认"])
        parts = phrases(row)
        self.assertEqual("".join(p["text"] for p in parts), row["text"])
        self.assertEqual(parts[0]["pause"], .4)
        self.assertIn("明显", parts[0]["instruction"])
        self.assertIn("略快", parts[0]["instruction"])
        self.assertIn("确认", parts[1]["instruction"])
        self.assertNotIn("确认", parts[0]["instruction"])

    def test_turn_pauses_only_at_boundaries(self):
        plan = [dict(speaker=s) for s in ("甲","乙","乙","narrator","甲")]
        queue = [[dict(pause=.1),dict(pause=.1)] for _ in plan]
        queue[3][-1]["pause"] = 1.2
        space_turns(plan,queue)
        self.assertEqual([t[-1]["pause"] for t in queue],[.72,.1,.92,1.2,.1])
        self.assertTrue(all(t[0]["pause"]==.1 for t in queue))

    def test_prevent_stale_overrides(self):
        row = line()
        seg = SimpleNamespace(segment_id="s01",text=row["text"])
        source = dict(text=seg.text,speaker="甲")
        for rule in (dict(source, text="另一个版本"), dict(source, speaker="乙"),
                     dict(source, seed=2**31),dict(source, parts={"1":{"spoken":"不同"}})):
            with self.assertRaises(ValueError):
                options_for(seg,row,{"s01":rule},phrases(row),23,2.)

    def test_voice_design_stable_and_distinct(self):
        story = SimpleNamespace(segments=[SimpleNamespace(type="dialogue",speaker="甲"),
                                          SimpleNamespace(type="narration",speaker="narrator")],
                                characters=[])
        roles,refs,designs = resolve_cast(story)
        self.assertFalse(refs)
        self.assertEqual(len(set(roles.values())),2)
        self.assertEqual(set(designs),{"甲","narrator"})
        self.assertEqual(roles,resolve_cast(story)[0])

    def test_review_strength_does_not_change_original(self):
        request = dict(text="你再说一遍。", seed=2**31-1, backend="breeze",
                       performance=dict(intensity=.82, emotion="angry"))
        result = speech_review.trial(request,{"source":request["text"]},{},
                                     {"intensity":{"target":.5}},1)
        self.assertEqual(result[0]["performance"]["intensity"], .5)
        self.assertIn("克制",result[0]["performance"]["delivery"])
        self.assertEqual(request["performance"]["intensity"], .82)
