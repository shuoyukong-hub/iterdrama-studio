"""Offline decisions and integration tests. No model or study output is required."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "desktop")]
from dialogue import speech_review as q


def item(text, emotion="happy", intensity=0.75, speaker="甲"):
    return {
        "text": text,
        "speaker": speaker,
        "voice": "F01",
        "emotion": emotion,
        "intensity": intensity,
        "scene_id": 1,
        "pause_after_s": 0.25,
    }


def evidence(src, actual, rules=None, **ac):
    base = {"top_hz": 270, "level": -10, "seconds": 3, "near_full": 12, "tail": False}
    line = q.prepare_line(src, rules or {})
    return q.evidence(line, {"text": actual}, dict(base, **ac))


class AlignmentTests(TestCase):
    def test_gap_and_homophones(self):
        z = evidence("先交订金。没人订，你抓紧。", "先交定金没人定")["text"]
        self.assertEqual([m["text"] for m in z["missing"]], ["你抓紧"])
        self.assertEqual(z["sound_edits"], 3)
        self.assertFalse(evidence("订金", "定金")["text"]["missing"])

    def test_negative_and_numbers(self):
        self.assertTrue(evidence("不要接电话", "要接电话")["text"]["critical"])
        self.assertTrue(evidence("十二点见", "十一点见")["text"]["critical"])
        self.assertEqual(evidence("12点见", "十二点见")["text"]["sound_edits"], 0)
        self.assertEqual(evidence("不能等", "不能再等")["text"]["sound_edits"], 1)

    def test_empty_or_unreliable_never_approved(self):
        before, after = evidence("先交订金", "订金"), evidence("先交订金", "")
        self.assertFalse(q.adjudicate(before, after, {"missing": ["先交"]})["accepted"])
        self.assertFalse(q.objectives({}, after, None))
        self.assertTrue(q.attention(after))

    def test_two_boundaries(self):
        s = "到账我确认。周日还没人订，你抓紧。"
        self.assertEqual(q.split_reading(s, 1)[-1], "周日还没人订，你抓紧。")
        self.assertEqual(q.split_reading(s, 2)[-1], "你抓紧。")
        self.assertEqual(q.split_reading("收到", 1), ["收到"])
        self.assertEqual("".join(q.split_reading(s, 2)), s)

    def test_inference_needs_context(self):
        sample = ["拼音是“liyuan”，哪个‘li’？", "梨花的梨。", "梨园里有梨园的树。"]
        self.assertEqual(q.infer_spelling(sample)["liyuan"], ("梨园", "梨园"))
        self.assertEqual(q.infer_spelling(sample)["li"], ("梨", "梨"))
        self.assertFalse(q.infer_spelling(["产品“li”，我的梨。"]))
        self.assertNotIn("li", q.infer_spelling(sample + ["李子的李。"]))
        self.assertFalse(q.infer_spelling(["拼音是“li”，你查查吧。"]))

    def test_manual_rules_do_not_rewrite_other_words(self):
        tables = q.reading_map([], "li=梨\nliyuan=梨园\n银行=银航")
        line = q.prepare_line("先读li，再读liyuan，list和li2不变。", tables)
        self.assertEqual(line["spoken"], "先读梨，再读梨园，list和li2不变。")
        for s in (
            "li=雷",
            "行=水",
            "一=衣",
            "li=梨\nli=犁",
            "大=太大",
            "不=部",
            "字=ji4",
        ):
            with self.assertRaises(ValueError, msg=s):
                q.parse_readings(s)

    def test_tones_and_polyphones(self):
        rules = q.reading_map([], "li=梨\nliyuan=梨园")
        state = evidence("是li和liyuan", "是李和离远", rules)["text"]
        self.assertEqual(state["pronunciation"], ["li", "liyuan"])
        word = "他长出一口气。"
        result = evidence(word, word, rules)["text"]
        self.assertTrue(result["ambiguous"])
        self.assertFalse(result["pronunciation"])
        self.assertIn("chang2", q.prepare_line(word, rules)["spoken"])
        self.assertFalse(q.prepare_line("种子长出一片新叶", rules)["changes"])

    def test_scoped_glossary_changes_only_matching_targets(self):
        plan = [item("林晓，好。"), item("林晓，再见。"), item("再见，林晓。")]
        src = "@2，3 林晓=林小"
        lines, pins = q.compile_readings(plan, src)
        self.assertEqual(set(pins), {"2", "3"})
        self.assertFalse(lines[0]["changes"])
        self.assertEqual(lines[1]["spoken"], "林小，再见。")
        self.assertEqual(lines[2]["source"], plan[2]["text"])
        self.assertEqual(lines, q.compile_readings(plan, src, pins=pins)[0])

    def test_scope_locks_text_and_speaker(self):
        plan = [item("王芳。"), item("王芳，好。")]
        src = "@2 王芳=王方"
        pins = q.compile_readings(plan, src)[1]
        for changed in [item("王芳，再见。"), item("王芳，好。", speaker="乙")]:
            with self.assertRaisesRegex(ValueError, "重新保存"):
                q.compile_readings([plan[0], changed], src, pins=pins)
        self.assertEqual(
            pins, q.compile_readings([item("别的台词"), plan[1]], src, pins=pins)[1]
        )

    def test_scope_wins_over_global_and_bad_rules_fail(self):
        data = [item("li"), item("li"), item("只谈list")]
        lines, pins = q.compile_readings(data, "li=梨\n@2 li=犁")
        self.assertEqual(set(pins), {"2"})
        self.assertEqual([line["spoken"] for line in lines], ["梨", "犁", "只谈list"])
        for wrong in (
            "@0 li=梨",
            "@4 li=梨",
            "@1,1 li=梨",
            "@3 li=梨",
            "@1 li=梨\n@1 li=犁",
            "@1 li=雷",
            "@2 一=衣",
            "@2",
            "@1 #空",
            "@1,3 li=梨",
            "@1 li=梨\n" * 1000,
        ):
            with self.subTest(rule=wrong[:30]), self.assertRaises(ValueError):
                q.compile_readings(data, wrong)
        with self.assertRaises(ValueError):
            q.compile_readings(data, "@1 li=梨", pins={})
        with self.assertRaises(ValueError):
            q.compile_readings([item("林晓")], "林晓=林小\n@1 晓=小")

    def test_distinguish_ordinary_homophones_from_ambiguous_pronunciation(self):
        rules = q.reading_map([], "王芳=王方\n林晓=林小\n银行=银航")
        for name in ("王芳", "林晓"):
            found = evidence(name, name, rules)["text"]
            self.assertFalse(found["ambiguous"])
            self.assertFalse(found["pronunciation"])
        self.assertTrue(evidence("银行", "银行", rules)["text"]["ambiguous"])
        self.assertTrue(evidence("王芳", "王峰", rules)["text"]["pronunciation"])

    def test_unscoped_plan_is_compatible(self):
        plan = [item("他长出一口气。"), item("请念li。")]
        for text in ("", "li=梨"):
            tab = q.reading_map(plan, text)
            lines, pins = q.compile_readings(plan, text)
            self.assertFalse(pins)
            self.assertEqual([q.prepare_line(r["text"], tab) for r in plan], lines)

    def test_director_preserves_source_and_identity(self):
        line = q.prepare_line("你念“li”。", q.reading_map([], "li=梨"))
        request = {
            "text": line["source"],
            "voice": "x",
            "seed": 33,
            "performance": {"emotion": "happy", "intensity": 0.85},
        }
        goals = {
            "pronunciation": ["li"],
            "intensity": {"initial": 0.85, "target": 0.54},
        }
        r = q.trial(request, line, evidence("你念梨", "你念李"), goals, 1)[0]
        self.assertEqual(
            (r["text"], r["voice"], r["performance"]["emotion"]),
            ("你念“梨”。", "x", "happy"),
        )
        self.assertEqual(request["text"], "你念“li”。")
        self.assertEqual(request["performance"]["intensity"], 0.85)
        self.assertNotEqual(r["seed"], q.trial(request, line, {}, goals, 2)[0]["seed"])

    def test_acoustic_warnings(self):
        sr = 32000
        x = np.sin(2 * np.pi * 200 * np.arange(sr) / sr) * 0.2
        a = q.acoustics(x)
        self.assertAlmostEqual(a["top_hz"], 200, delta=6)
        self.assertFalse(a["tail"])
        y = np.concatenate(
            [x, np.zeros(4000), np.sign(np.sin(np.arange(2100) * 2)) * 0.08]
        )
        self.assertTrue(q.acoustics(y)["tail"])
        for bad in (np.array([]), np.zeros(sr), np.array([np.nan])):
            with self.assertRaises(ValueError):
                q.acoustics(bad)

    def test_context_and_role(self):
        plan = [item("他抹了把脸，笑了。", speaker="narrator"), item("好。")]
        info = {"top_hz": 320, "level": -7, "near_full": 30, "seconds": 2}
        ref = {"top_hz": 190, "level": -12}
        self.assertIsNone(q.intensity_risk(plan, 0, info, ref))
        self.assertLess(q.intensity_risk(plan, 1, info, ref)["target"], 0.5)
        plan[1]["emotion"] = "neutral"
        self.assertIsNone(q.intensity_risk(plan, 1, info, ref))

    def test_prevent_overcorrection(self):
        original = "不要走，十二点上车。"
        prev = evidence(original, original)
        goals = {"intensity": {"target": 0.52}}
        for text, kw in [
            (original, {}),
            ("要走十二点上车", {"level": -14}),
            ("不要走十三点上车", {"level": -14}),
            (original, {"level": -26}),
            (original, {"level": -13, "tail": True}),
            (original, {"level": -13, "near_full": 80}),
            (original, {"level": -12, "seconds": 9}),
        ]:
            self.assertFalse(
                q.adjudicate(prev, evidence(original, text, **kw), goals)["accepted"]
            )
        self.assertTrue(
            q.adjudicate(prev, evidence(original, original, level=-12), goals)[
                "accepted"
            ]
        )

    def test_no_compensation_for_new_missing(self):
        src = "周日还没人订，你抓紧。"
        prev = evidence(src, "周日还没人定")
        goals = {"missing": ["你抓紧"]}
        self.assertTrue(q.adjudicate(prev, evidence(src, src), goals)["accepted"])
        self.assertFalse(
            q.adjudicate(prev, evidence(src, "周日还人订你抓紧"), goals)["accepted"]
        )
        self.assertFalse(
            q.adjudicate(prev, evidence(src, "还没人订你抓紧"), goals)["accepted"]
        )


class ReviewIntegrationTests(TestCase):
    def setUp(self):
        import voice_quality as vq
        from local_speech import LocalRequests
        from studio_data import save

        self.v = vq
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        folder = home / "book"
        folder.mkdir()
        (home / "indextts").mkdir()
        (home / "indextts/infer_v2.py").touch()
        (home / "model").mkdir()
        for name in ("config.yaml", "model.pt", "tokens.json"):
            (home / "model" / name).touch()
        cfg = {
            "tts_engine": "index_tts2",
            "tts_model_dir": str(home / "model"),
            "tts_python": sys.executable,
            "asr_python": sys.executable,
            "asr_model_dir": str(home / "model"),
            "quality_enabled": True,
            "quality_rounds": 2,
        }
        key = "f" * 32
        save(home / "references/voices.json", {key: {"name": "甲", "transcript": ""}})
        self.signal = (0.09 * np.sin(np.arange(30000) * 0.04)).astype("float32")
        sf.write(home / "references" / (key + ".wav"), self.signal, 32000)
        local = LocalRequests(cfg, home, {"甲": key})
        first = "今天起风了。你抓紧。"
        self.project = {
            "plan": [item(first, "neutral"), item("我听到了。", "neutral")],
            "audio": {},
        }
        self.local, self.folder = local, folder
        self.job = (
            self.project,
            folder,
            local,
            vq.original_requests(self.project, local),
        )
        self.calls = []

        def infer(reqs, callback, progress):
            for i, r in enumerate(reqs):
                self.calls.append(r["text"])
                frames = 30000 if len(q.plain(r["text"])) >= 4 else 12600
                if len(self.calls) > 2:
                    frames = min(frames, 15000)
                # Different WAVs must have different cache identities.
                callback(i, self.signal[:frames] * (0.80 + 0.01 * len(self.calls)))

        local.infer = infer

    def render(self, outputs, strict=False):
        responses = iter(outputs)

        def asr(cfg, home, paths, publish, progress):
            for i, _ in enumerate(paths):
                value = next(responses)
                if isinstance(value, Exception):
                    raise value
                publish(i, {"text": value, "model": "offline-test"})

        with patch.object(self.v, "transcribe", side_effect=asr):
            self.v.run_batch([self.job], lambda msg: None, strict=strict)
        return self.project["audio"]

    def test_repair_round2_and_exact_offsets(self):
        audio = self.render(
            ["今天起风了", "我听到了", "今天起风了", "今天起风了你抓紧"]
        )
        report = self.v.load_report(self.project, self.folder)
        self.assertTrue(audio["quality"]["completed"])
        self.assertEqual(report["rows"][0]["accepted_round"], 2)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(report["summary"]["rejected"], 1)
        self.assertEqual(
            report["before"]["records"][1]["key"], audio["records"][1]["key"]
        )
        self.assertNotEqual(report["before"]["file"], audio["file"])
        for side in ("before", "after"):
            info = report[side]
            rec = info["records"]
            self.assertEqual(
                rec[0]["end_sample"] + rec[0]["inserted_samples"],
                rec[1]["start_sample"],
            )
            self.assertEqual(
                rec[1]["end_sample"], sf.info(self.folder / info["file"]).frames
            )
            self.v.select_version(self.project, self.folder, side)
            self.assertEqual(self.project["audio"]["file"], info["file"])
        self.assertEqual(self.render([]), audio)
        self.assertEqual(len(self.calls), 6)
        self.v.render_reviewed(self.project, self.folder, self.local, print, 0)
        self.assertEqual(len(self.calls), 6)
        self.v.render_reviewed(
            self.project, self.folder, self.local, print, 0, force=True
        )
        self.assertEqual(len(self.calls), 7)
        self.assertFalse(self.project["audio"])

    def test_reject_all_and_keep_master(self):
        audio = self.render(["今天起风了", "我听到了", "今天起风了", ""])
        report = self.v.load_report(self.project, self.folder)
        self.assertEqual(report["summary"]["rejected"], 2)
        self.assertEqual(report["before"]["file"], audio["file"])
        self.assertTrue(report["rows"][0]["attention"])
        self.project["plan"][0]["text"] = "变更的台词"
        with self.assertRaises(ValueError):
            self.v.load_report(self.project, self.folder)

    def test_recognition_failure_cannot_pass(self):
        audio = self.render([RuntimeError("转写进程终止")])
        self.assertFalse(audio["quality"]["completed"])
        self.assertTrue((self.folder / audio["file"]).exists())
        self.assertEqual(len(self.calls), 2)
        with self.assertRaises(RuntimeError):
            self.render([RuntimeError("转写进程终止")], strict=True)

    def test_report_and_file_integrity(self):
        audio = self.render(["今天起风了你抓紧", "我听到了"])
        report = self.v.load_report(self.project, self.folder)
        self.assertEqual(report["summary"]["trials"], 0)
        (self.folder / audio["file"]).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.v.select_version(self.project, self.folder, "before")
        path = self.folder / ("review-" + audio["quality"]["report"] + ".json")
        path.write_text("{}", "utf8")
        with self.assertRaises(ValueError):
            self.v.load_report(self.project, self.folder)
        self.project["audio"]["quality"]["report"] = "../../outside"
        with self.assertRaises(ValueError):
            self.v.load_report(self.project, self.folder)

    def test_timeout(self):
        from unittest.mock import Mock

        from local_speech import wait_file

        proc = Mock()
        proc.poll.return_value = None
        with (
            patch("local_speech.time.monotonic", side_effect=[0.0, 1201.0]),
            self.assertRaises(RuntimeError),
        ):
            wait_file(proc, self.folder / "missing.json")

    def test_optional_manual_mix_leaves_automatic_decision_intact(self):
        import io

        initial = self.render(["今天起风了", "我听到了", "今天起风了", ""])
        report = self.v.load_report(self.project, self.folder)
        blob = self.v.listen_candidate(self.folder, report, 0, 1)
        self.assertEqual(sf.info(io.BytesIO(blob)).samplerate, 32000)
        self.v.manual_choice(self.project, self.folder, 0, 1)
        user = self.project["audio"]
        self.assertEqual(user["quality"]["active"], "manual")
        self.assertNotEqual(user["sha256"], initial["sha256"])
        self.assertEqual(self.v.load_report(self.project, self.folder), report)
        self.assertEqual(report["rows"][0]["accepted_round"], 0)
        for target in ["before", "after", "manual"]:
            self.v.select_version(self.project, self.folder, target)
            current = self.project["audio"]
            self.assertEqual(
                current["sha256"],
                user["sha256"] if target == "manual" else initial["sha256"],
            )
        with self.assertRaises(ValueError):
            self.v.manual_choice(self.project, self.folder, 0, 3)
        self.v.manual_choice(self.project, self.folder, 0, 0)
        self.assertEqual(self.project["audio"], initial)
        self.assertEqual(len(self.calls), 6)

    def test_sensitive_retry_depends_on_rejected_take(self):
        line = q.prepare_line("这是拼音“liyuan”", q.reading_map([], "liyuan=梨园"))
        prev = {"evidence": evidence("梨园", "离远", q.reading_map([], "梨园=梨园"))}
        prev["evidence"]["text"]["pronunciation"] = ["liyuan"]
        self.assertIn("li2 yuan2", q.pronunciation_prompt(line, prev))
        prev["evidence"]["text"]["pronunciation"] = []
        self.assertIn("梨园", q.pronunciation_prompt(line, prev))
        goal = {"initial": 0.8, "target": 0.56}
        prev["evidence"]["audio"].update(level=-6, near_full=40)
        v = q.retry_intensity(goal, evidence("原声", "原声"), prev)
        self.assertLess(v, 0.56)

    def test_preview_after_cache_clear_uses_retained_master(self):
        audio = self.render(["今天起风了", "我听到了", "今天起风了你抓紧"])
        report = self.v.load_report(self.project, self.folder)
        self.v.checked_candidate(self.folder, report["rows"][0], 1).unlink()
        sample = self.v.render_reviewed(self.project, self.folder, self.local, print, 0)
        self.assertEqual(sf.info(sample).frames, audio["records"][0]["samples"])
        self.assertEqual(len(self.calls), 4)

    def test_recovered_words_cannot_mask_new_substitution(self):
        src = "听我说，现在走。"
        base = evidence(src, "听我说")
        alt = evidence(src, "听你说现在走")
        self.assertFalse(q.adjudicate(base, alt, {"missing": ["现在走"]})["accepted"])

    def test_preview_only_requires_selected_speaker(self):
        self.project["plan"].append(item("另外一句。", speaker="乙"))
        self.v.render_reviewed(self.project, self.folder, self.local, print, 1)
        self.assertEqual(self.calls, ["我听到了。"])
