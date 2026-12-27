"""Offline regressions for handoffs between script, review, direction and rendering."""

import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "scripts", "desktop")]
import run_audio_drama as cli
import studio_data as data
from audio_drama import model_router as router
from audio_drama.breeze_render import _plan
from audio_drama.review_state import (
    current_review,
    current_score,
    decision_score,
    pin_legacy_review,
    text_ready,
)
from dialogue.breeze import Breeze, canonical, digest
from emotion_arc.arc_predictor import EmotionArc
from emotion_arc.performance_plan import build_performance_plan

EXAMPLE = ROOT / "docs/examples/voice_check.json"


def evaluation(raw=4.5, verified=4.125):
    return dict(
        overall_score=raw,
        assessment=dict(decision_quality=verified, ready=True),
        fact_audit=dict(release_decision=dict(eligible=True, retained_score=verified)),
    )


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.p = data.imported(EXAMPLE)
        self.p["threshold"] = 4.0
        self.good = data.snapshot(self.p, "评审 · 第 1 轮", evaluation())

    def test_verified_value_and_raw_history(self):
        self.assertEqual(current_score(self.p), 4.125)
        self.assertTrue(text_ready(self.p))
        self.assertEqual(self.good["evaluation"]["overall_score"], 4.5)
        self.assertEqual(decision_score(dict(overall_score=3.8)), 3.8)

    def test_rejected_candidate_not_current_or_retained_score(self):
        candidate = evaluation(4.75, 3.625)
        candidate["fact_audit"]["release_decision"]["retained_score"] = 4.125
        data.snapshot(self.p, "回滚", candidate, False)
        self.assertIs(current_review(self.p), self.good)
        self.assertEqual(decision_score(candidate), 3.625)

    def test_each_brief_input_invalidates_old_judgment(self):
        for key, value in dict(
            premise="新梗概",
            requirements="新条件",
            threshold=4.2,
            low=50,
            high=160,
            target=86,
            cast="新角色",
            genre="喜剧",
            title="新题",
        ).items():
            with self.subTest(key=key):
                project = dict(self.p, **{key: value})
                self.assertIsNone(current_score(project))
                self.assertFalse(text_ready(project))

    def test_legacy_brief_is_pinned_before_edit(self):
        self.good.pop("review_key")
        pin_legacy_review(self.p)
        self.p["requirements"] = "更改条件"
        self.assertIsNone(current_review(self.p))

    def test_bookmark_render_and_preferences_are_not_text_edits(self):
        data.snapshot(self.p, "手动保存")
        self.p.update(status="已合成", limit=8, active_revision=False, auto_review=False)
        self.assertTrue(text_ready(self.p))
        data.snapshot(self.p, "历史恢复")
        self.assertIsNone(current_score(self.p))

    def test_text_and_release_are_independent(self):
        self.p["story"]["segments"][1]["text"] += "改"
        self.assertIsNone(current_score(self.p))
        self.p["story"] = copy.deepcopy(self.good["story"])
        self.good["text_passed"] = False
        self.assertFalse(text_ready(self.p))
        self.assertEqual(current_score(self.p), 4.125)

    def test_unresolved_fact_is_not_released_by_high_score(self):
        for field in (
            dict(pending_hard_requirements=["x"]),
            dict(closure_check=dict(classification_conflicts=[{}])),
            dict(release_decision=dict(barriers=["review"])),
            dict(release_decision=dict(eligible=False)),
        ):
            self.good["evaluation"]["fact_audit"] = field
            self.assertFalse(text_ready(self.p))

    def test_legacy_stale_survives_reimport_and_audio_progress(self):
        self.good.pop("review_key")
        self.p.update(status="设定已变更 · 请重新评审", requirements="已改要求")
        self.assertIsNone(current_score(self.p))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "旧工程.json"
            data.save(path, self.p)
            other = data.imported(path)
            for work in (self.p, other):
                pin_legacy_review(work)
                work["status"] = "已合成"
                self.assertIsNone(current_score(work))
                self.assertFalse(text_ready(work))
                data.snapshot(work, "评审 · 第 1 轮", evaluation())
                self.assertTrue(text_ready(work))

    def test_legacy_missing_ids_are_filled_before_evaluation_snapshot(self):
        rows = self.p["story"]["segments"]
        for row in rows:
            row.pop("segment_id")
        rows[-1]["segment_id"] = "s0001"
        original = dict(story=self.p["story"], evaluation=dict(overall_score=4.125))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "旧单稿.json"
            data.save(path, original)
            project = data.imported(path)
            self.assertEqual(current_score(project), 4.125)
            self.assertEqual(project["history"][-1]["story"], project["story"])
            self.assertEqual(project["story"]["segments"][0]["segment_id"], "s0002")
            self.assertEqual(project["story"], data.imported(path)["story"])

    def test_settings_and_score_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "工作台.json"
            self.p.update(whole_revision=False, status="已合成")
            data.save(path, self.p)
            imported = data.imported(path)
            self.assertEqual(current_score(imported), 4.125)
            self.assertTrue(text_ready(imported))
            self.assertFalse(imported["whole_revision"])
            imported["requirements"] = "新条件"
            data.save(path, imported)
            self.assertIsNone(current_score(data.imported(path)))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        keys = (
            role + "_" + attr
            for role in ("WRITER", "EVALUATOR", "DEEPSEEK")
            for attr in ("API_KEY", "MODEL", "BASE_URL")
        )
        self.enter_env = patch.dict(os.environ, {key: "" for key in keys})
        self.enter_env.start()
        self.addCleanup(self.enter_env.stop)
        local_settings = patch.object(router, "_load_project_dotenv", return_value={})
        self.envfile = local_settings.start()
        self.addCleanup(local_settings.stop)
        router.clear_cache()
        self.addCleanup(router.clear_cache)

    def test_three_public_defaults_agree(self):
        env = dict(
            row.split("=", 1)
            for row in (ROOT / ".env.example").read_text("utf-8-sig").splitlines()
            if row and not row.startswith("#") and "=" in row
        )
        for role in ("writer", "evaluator"):
            self.assertEqual(data.DEFAULTS[role], router.get_model(role))
            self.assertEqual(data.DEFAULTS[role], env[role.upper() + "_MODEL"])
            self.assertEqual(data.DEFAULTS[role + "_url"], env[role.upper() + "_BASE_URL"])
        self.assertNotEqual(router.get_model("writer"), router.get_model("evaluator"))

    def test_director_uses_one_complete_profile(self):
        os.environ.update(
            DEEPSEEK_API_KEY="old", DEEPSEEK_BASE_URL="https://old.invalid/v1", DEEPSEEK_MODEL="old-model"
        )
        self.assertEqual(router.director_settings(), ("old", "https://old.invalid/v1", "old-model"))
        os.environ.update(
            WRITER_API_KEY="new", WRITER_BASE_URL="https://new.invalid/v1", WRITER_MODEL="new-model"
        )
        self.assertEqual(router.director_settings(), ("new", "https://new.invalid/v1", "new-model"))
        from dialogue.Voice_Prompt import default_voice_model

        self.assertEqual(default_voice_model(), "new-model")

    def test_loopback_never_uses_project_cloud_key(self):
        self.envfile.return_value = {"WRITER_API_KEY": "remote-only"}
        os.environ.update(WRITER_BASE_URL="http://127.0.0.1:8011/v1", WRITER_MODEL="local")
        self.assertEqual(
            router.director_settings(), ("local-loopback", "http://127.0.0.1:8011/v1", "local")
        )
        with router.get_client("writer") as client:
            self.assertEqual(client.api_key, "local-loopback")

    def test_loopback_is_literal_and_remote_requires_https(self):
        for host in ("127.0.0.1", "localhost", "[::1]"):
            self.assertTrue(router.local_endpoint(f"http://{host}:8001/v1"))
        self.assertFalse(router.local_endpoint("https://endpoint.invalid/v1"))
        for url in (
            "http://remote.invalid",
            "http://localhost.invalid",
            "http://localhost@outside.invalid",
            "https://usr@localhost/v1",
            "https://host/v1?q=key",
            "http://127.0.0.1:70000",
            "http://127.0.0.1:0",
            "http://localhost\\@remote.invalid",
            "file:///a",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                router.local_endpoint(url)


class CastingTests(unittest.TestCase):
    def test_all_personality_coordinates_survive(self):
        from emotion_arc.voice_binder_v2 import character_to_target_vector

        for trait, expected in (
            ("热情", dict(warmth=5, energy=4)),
            ("活泼", dict(seriousness=1, energy=5)),
            ("沉稳", dict(seriousness=4, energy=2)),
        ):
            actor = SimpleNamespace(age_band="adult", gender="female", personality=trait)
            vec = character_to_target_vector(actor, {})
            self.assertEqual({k: vec[k] for k in expected}, expected)

    @patch.dict(os.environ, SPEAKER_REGISTRY_PATH="", SPEAKER_REGISTRY_V2_PATH="")
    def test_project_registry_and_utf8_fallback(self):
        from emotion_arc import voice_binder_v2 as binder

        self.assertEqual(binder._PROJECT_DIR, ROOT)
        with tempfile.TemporaryDirectory() as temp, patch.object(binder, "_PROJECT_DIR", Path(temp)):
            original = Path(temp) / "configs/speaker_registry.json"
            original.parent.mkdir()
            original.write_text('{"speaker_registry": {"原版": {}}}', encoding="utf-8-sig")
            self.assertIn("原版", binder.load_registry_v2())
            original.with_name("speaker_registry_v2.json").write_text(
                '{"speaker_registry":{"新版":{}}}', encoding="utf-8"
            )
            self.assertIn("新版", binder.load_registry_v2())

    def test_external_banks_are_not_mixed_with_project_speakers(self):
        from audio_drama.config import Config
        from audio_drama.voice_binder import load_registry
        from emotion_arc.voice_binder_v2 import load_registry_v2

        with tempfile.TemporaryDirectory() as temp, patch.object(Config, "_instance", None):
            main = Path(temp) / "自选音色.json"
            extra = main.with_name("特征.json")
            main.write_text('{"speaker_registry":{"演员甲":{}}}', encoding="utf-8-sig")
            with patch.dict(os.environ, SPEAKER_REGISTRY_PATH=str(main), SPEAKER_REGISTRY_V2_PATH=""):
                self.assertEqual(list(load_registry()), ["演员甲"])
                self.assertEqual(list(load_registry_v2()), ["演员甲"])
                os.environ["SPEAKER_REGISTRY_V2_PATH"] = str(extra)
                with self.assertRaisesRegex(FileNotFoundError, "SPEAKER_REGISTRY_V2_PATH"):
                    load_registry_v2()
                extra.write_text(
                    '{"speaker_registry":{"演员甲":{"style":{"age_group":3}}}}', encoding="utf-8"
                )
                self.assertIn("style", load_registry_v2()["演员甲"])
                self.assertNotIn("style", load_registry()["演员甲"])
                main.write_text("[]", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_registry()

    def test_installed_package_ignores_unrelated_environment_files(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(router, "_PROJECT_DOTENV", {}):
            base = Path(temp)
            (base / ".env").write_text("WRITER_MODEL=unrelated", encoding="utf-8")
            with patch.object(router, "__file__", str(base / "site-packages/audio_drama/model_router.py")):
                self.assertEqual(router._load_project_dotenv(), {})
            (base / "pyproject.toml").touch()
            with patch.object(router, "__file__", str(base / "src/audio_drama/model_router.py")):
                self.assertEqual(router._load_project_dotenv(), {"WRITER_MODEL": "unrelated"})


class PrivateCastingTests(unittest.TestCase):
    def setUp(self):
        from audio_drama.generator import CharacterSpec, Story, Segment

        self.actor = CharacterSpec("师傅", [], "male", "middle_aged", "热心", "司机")
        self.story = Story(
            "复检",
            30,
            [self.actor],
            [
                Segment("dialogue", self.actor.name, "到终点了。", "x1"),
                Segment("narration", "narrator", "车门顺势打开。", "x2"),
            ],
        )
        self.bank = {
            "private_narrator": {"desc": "旁白", "gender": "female"},
            "driver": {"gender": "male", "desc": "男声"},
        }

    def test_narrator_and_suggested_ids_must_belong_to_the_active_registry(self):
        from audio_drama import voice_binder as binder

        with (
            patch.object(binder, "load_model_and_tokenizer", return_value=(None, None)),
            patch.object(
                binder,
                "llm_chat",
                return_value=("", '{"师傅":"driver","叙事者":"external","narrator":"gone"}'),
            ) as llm,
        ):
            cast = binder.bind_voices([self.actor], registry=self.bank)
        self.assertEqual(cast, {"师傅": "driver", "narrator": "private_narrator"})
        self.assertNotIn("aishell3_ssb0261", str(llm.call_args))
        with self.assertRaisesRegex(ValueError, "不存在"):
            binder.bind_voices([self.actor], {"师傅": "不存在"}, registry=self.bank)

    def test_fixed_private_bank_and_manual_choices(self):
        from emotion_arc.voice_binder_v2 import bind_voices_v2, match_speaker
        from audio_drama.voice_binder import bind_voices

        self.assertEqual(match_speaker({}, self.bank, {"private_narrator"}, "fixed"), "driver")
        for mode in ("intelligent", "fixed", "random", "gender_only"):
            cast = bind_voices_v2([self.actor], match_mode=mode, registry=self.bank)
            self.assertEqual(set(cast.values()), set(self.bank))
        override = {"师傅": "private_narrator", "narrator": "driver"}
        self.assertEqual(bind_voices([self.actor], override, registry=self.bank, use_llm=False), override)
        self.assertEqual(bind_voices_v2([self.actor], override, registry=self.bank), override)
        with self.assertRaises(ValueError):
            bind_voices_v2([self.actor], {"师傅": "unknown"}, registry=self.bank)

    def test_small_feature_table_is_used_and_invalid_configs_never_downgrade(self):
        from audio_drama.atts_bridge import _legacy_cast
        from audio_drama.config import Config

        with tempfile.TemporaryDirectory() as temp, patch.object(Config, "_instance", None):
            feature = Path(temp) / "小样本.json"
            with patch.dict(os.environ, SPEAKER_REGISTRY_V2_PATH=str(feature)):
                with self.assertRaisesRegex(FileNotFoundError, "小样本"):
                    _legacy_cast(self.story, self.bank, {}, "intelligent", False, False)
                for payload in (
                    "{}",
                    '{"speaker_registry":{"x":42}}',
                    '{"speaker_registry":{"foreign":{}}}',
                ):
                    feature.write_text(payload, encoding="utf8")
                    with self.assertRaises(ValueError):
                        _legacy_cast(self.story, self.bank, {}, "intelligent", False, False)
                feature.write_text(
                    '{"speaker_registry":{"private_narrator":{"gender":"male"},"driver":{"gender":"female"}}}',
                    encoding="utf8",
                )
                cast, files = _legacy_cast(self.story, self.bank, {}, "intelligent", False, False)
                self.assertEqual(cast["师傅"], "private_narrator")
                self.assertFalse(files)

    def test_old_speaker_ids_align_without_overwriting_exact_matches(self):
        from audio_drama.atts_bridge import _feature_bank

        primary = {"aishell3_ssb0010": {}, "aishell3_ssb0261": {}}
        side = {"SSB0010": {"age": 1}, "aishell3_ssb0261": {"age": 2}, "SSB0261": {"age": 3}}
        expected = {"aishell3_ssb0010": {"age": 1}, "aishell3_ssb0261": {"age": 2}}
        for keys in [side, dict(reversed(list(side.items())))]:
            self.assertEqual(_feature_bank(primary, keys, True), expected)

    def test_relative_audio_is_resolved_and_missing_manual_files_are_not_substituted(self):
        from audio_drama.atts_bridge import _legacy_cast, _checked_references
        from audio_drama.config import Config

        with tempfile.TemporaryDirectory() as temp, patch.object(Config, "_instance", None):
            base = Path(temp)
            voice_file = base / "本机音色.json"
            self.bank["old"] = {"ref_audio": "missing.wav", "gender": "male"}
            for key in ["driver", "private_narrator"]:
                self.bank[key]["ref_audio"] = key + ".wav"
                (base / (key + ".wav")).touch()
            voice_file.write_text(json.dumps({"speaker_registry": self.bank}), encoding="utf8")
            with patch.dict(os.environ, SPEAKER_REGISTRY_PATH=str(voice_file), SPEAKER_REGISTRY_V2_PATH=""):
                cast, files = _legacy_cast(self.story, self.bank, {}, "intelligent", False, False)
                cache = _checked_references(self.story, cast, files, self.bank)
                self.assertEqual(Path(cache["师傅"][0]), base / "driver.wav")
                self.assertEqual(Path(cache["narrator"][0]), base / "private_narrator.wav")
                with self.assertRaisesRegex(FileNotFoundError, "师傅"):
                    _legacy_cast(self.story, self.bank, {"师傅": "old"}, "intelligent", False, False)
                with self.assertRaisesRegex(FileNotFoundError, "师傅"):
                    _checked_references(self.story, cast, {}, self.bank)

    def test_fixed_selection_does_not_advance_global_randomness(self):
        import random
        from emotion_arc.voice_binder_v2 import bind_voices_v2

        initial = random.getstate()
        bind_voices_v2([self.actor], match_mode="random", registry=self.bank)
        self.assertEqual(random.getstate(), initial)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "初稿.json"
        self.source.write_text(EXAMPLE.read_text("utf-8"), encoding="utf-8-sig")
        self.seed = cli.load_story_from_json(self.source)

    def test_comma_inside_character_is_not_a_new_actor(self):
        self.assertEqual(
            cli.parse_characters("甲(男,中年,稳重,司机),乙（女，青年，干练）"),
            "甲：男，中年，稳重，司机。\n乙：女，青年，干练。",
        )
        with self.assertRaises(ValueError):
            cli.parse_characters("甲(男,中年")

    def test_bom_validation_calls_neither_model_nor_tts(self):
        with (
            patch.object(cli, "run_loop") as loop,
            patch.object(cli, "_import_synthesize") as voice,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(["--from-json", str(self.source), "--no-audio"]), 0)
            loop.assert_not_called()
            voice.assert_not_called()

    def test_revise_keeps_original_and_exports_review(self):
        before = self.source.read_bytes()
        project = self.root / "history.json"
        evaluation_row = evaluation()
        row = SimpleNamespace(
            iteration=1,
            story=self.seed,
            accepted=True,
            decision="基线",
            phase="draft",
            evaluation=SimpleNamespace(as_dict=lambda: evaluation_row),
        )
        result = SimpleNamespace(
            story=self.seed, final_score=4.125, iterations=[row], stop_reason="完成", passed=True
        )
        args = [
            "--from-json",
            str(self.source),
            "--revise",
            "--max-iters",
            "1",
            "--no-audio",
            "--requirements",
            "归还雨伞",
            "--review-out",
            str(project),
        ]
        with patch.object(cli, "run_loop", return_value=result) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
        self.assertEqual(run.call_args.kwargs["seed_story"].as_dict(), self.seed.as_dict())
        self.assertEqual(run.call_args.kwargs["hard_requirements"], "归还雨伞")
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(
            cli.load_story_from_json(self.source.with_suffix(".revised.json")).as_dict(),
            self.seed.as_dict(),
        )
        restored = data.imported(project)
        self.assertEqual(current_score(restored), 4.125)
        self.assertTrue(text_ready(restored))

    def test_require_pass_stops_failed_and_overlength_candidates(self):
        for passed, target in ((False, 85), (True, 900)):
            result = SimpleNamespace(
                story=self.seed, final_score=4.25, iterations=[], stop_reason="停", passed=passed
            )
            with (
                patch.object(cli, "run_loop", return_value=result),
                patch.object(cli, "_import_synthesize") as voice,
                redirect_stdout(io.StringIO()),
            ):
                rc = cli.main(
                    [
                        "--from-json",
                        str(self.source),
                        "--revise",
                        "--require-pass",
                        "--word-count",
                        str(target),
                    ]
                )
                self.assertEqual(rc, 3)
                self.assertTrue(self.source.with_suffix(".revised.json").exists())
                voice.assert_not_called()

    def test_output_collisions_and_bad_flags_are_rejected_before_calls(self):
        for extra in (
            ["--story-out", str(self.source)],
            ["--trace", str(self.source)],
            ["--fast"],
            ["--neutral", "--replan"],
            ["--max-iters", "0"],
            ["--require-pass"],
            ["--revise", "--threshold", "6"],
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(["--from-json", str(self.source), *extra])

    def test_revision_budget_inherited_and_explicitly_overridden(self):
        data.save(
            self.source,
            dict(
                story=self.seed.as_dict(),
                limit=1,
                active_revision=False,
                whole_revision=False,
                threshold=4.25,
            ),
        )
        result = SimpleNamespace(
            story=self.seed, final_score=4.25, iterations=[], stop_reason="完成", passed=True
        )
        for flags, expected in (
            ([], (1, False, False)),
            (["--max-iters", "2", "--whole-revision"], (2, True, True)),
            (["--targeted-revision"], (1, True, False)),
        ):
            with patch.object(cli, "run_loop", return_value=result) as run, redirect_stdout(io.StringIO()):
                cli.main(["--from-json", str(self.source), "--revise", "--no-audio", *flags])
            opts = run.call_args.kwargs
            self.assertEqual(
                (opts["max_iterations"], opts["active_revision"], opts["whole_revision"]), expected
            )
            self.assertEqual(opts["quality_threshold"], 4.25)

    def test_remote_neutral_manifest_cannot_force_an_automatic_plan(self):
        for backend in ("doubao", "minimax"):
            saved = dict(
                story=self.seed.as_dict(), backend=backend, performance_plan=[{"reason": "保守基线"}]
            )
            data.save(self.source, saved)
            flags = ["--from-json", str(self.source), "--tts-backend", backend]
            opts = cli.render_options(cli.parse_args(flags), saved, self.seed)
            self.assertIsNone(opts["performance_plan"])
            plan_file = self.root / "explicit.json"
            data.save(plan_file, saved["performance_plan"])
            opts = cli.render_options(cli.parse_args(flags + ["--plan", str(plan_file)]), saved, self.seed)
            self.assertEqual(opts["performance_plan"], saved["performance_plan"])

    def test_bad_nested_fields_produce_actionable_errors(self):
        bad = dict(self.seed.as_dict(), word_count=[])
        data.save(self.source, bad)
        for read in (cli.load_story_from_json, data.imported):
            with self.assertRaisesRegex(ValueError, "word_count"):
                read(self.source)
        for field in ("assessment", "fact_audit"):
            data.save(
                self.source, dict(story=self.seed.as_dict(), evaluation={field: None, "overall_score": 4})
            )
            with self.assertRaisesRegex(ValueError, field):
                data.imported(self.source)

    def test_bad_cast_ids_and_segments_are_rejected(self):
        for field, value in (
            ("characters", []),
            ("segments", None),
            ("segments", [{"type": "dialogue", "speaker": []}]),
        ):
            obj = self.seed.as_dict()
            obj[field] = value
            with self.assertRaises(ValueError):
                cli.story_from_payload(obj)
        for field in ("characters", "segments"):
            obj = self.seed.as_dict()
            obj[field].append(copy.deepcopy(obj[field][0]))
            with self.assertRaises(ValueError):
                cli.story_from_payload(obj)


class PlanHandoffTests(unittest.TestCase):
    def setUp(self):
        self.story = cli.load_story_from_json(EXAMPLE)
        self.voices = {s.speaker: s.speaker for s in self.story.segments}
        self.plan = build_performance_plan(self.story, self.voices, contextual=False)
        self.arc = EmotionArc.from_dict(
            dict(
                title="test",
                arc=[dict(position_pct=i / 2, emotion="neutral", intensity=0.35) for i in range(3)],
            )
        )

    def automatic(self, history=(), scenes=None, **kwargs):
        from audio_drama.breeze_render import _plan

        with (
            patch("emotion_arc.arc_predictor.predict_emotion_arc", return_value=self.arc) as predict,
            patch("audio_drama.breeze_render.build_performance_plan", return_value=self.plan) as director,
            patch("dialogue.Voice_Prompt.default_voice_model", return_value="test-writer"),
        ):
            plan, meta, arc, reused = _plan(
                self.story, self.voices, "contextual", scenes, history=history, **kwargs
            )
            self.assertEqual(predict.call_count, int(not reused))
            self.assertEqual(director.call_count, int(not reused))
        return dict(
            backend="breeze",
            performance_plan=plan,
            emotion_arc=arc,
            planning=meta,
            plan_hash=digest(canonical([plan, arc])),
        ), reused

    def test_reuse_only_same_valid_contextual_plan(self):
        old, reused = self.automatic()
        self.assertFalse(reused)
        self.assertTrue(self.automatic([old])[1])
        self.assertFalse(self.automatic([old], scenes=[{"channel": "radio"}])[1])
        for mutation in (
            dict(backend="other"),
            dict(plan_hash="corrupt"),
            dict(planning={}),
            dict(planning=dict(old["planning"], mode="neutral")),
            dict(emotion_arc=None),
            dict(planning=dict(old["planning"], model="other")),
        ):
            self.assertFalse(self.automatic([{**old, **mutation}])[1])

    def test_neutral_and_explicit_never_trigger_director(self):
        with patch("emotion_arc.arc_predictor.predict_emotion_arc") as predict:
            self.assertEqual(_plan(self.story, self.voices, "neutral", None)[1]["mode"], "neutral")
            self.assertEqual(
                _plan(self.story, self.voices, "contextual", None, supplied=self.plan)[1]["mode"],
                "explicit",
            )
            predict.assert_not_called()

    def test_busy_then_success_cached_and_bad_input_never_retried(self):
        calls, notices = [], []
        audio = (0.12 * np.sin(np.arange(12000) * 0.1) * 32767).astype("<i2").tobytes()

        def handle(req):
            if req.url.path == "/health":
                return httpx.Response(200, json=dict(status="ok", sample_rate=24000))
            if req.url.path == "/v1/model":
                return httpx.Response(
                    200, json=dict(model_digest="demo", max_new_tokens=1500, frame_rate=12.5)
                )
            calls.append(1)
            if len(calls) == 3:
                return httpx.Response(
                    200,
                    content=audio,
                    headers={
                        "content-type": "audio/pcm",
                        "x-sample-rate": "24000",
                        "x-sample-format": "s16le",
                    },
                )
            return httpx.Response([409, 503, 200, 422][min(3, len(calls) - 1)], text="private response")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("dialogue.breeze.time.sleep") as wait,
            Breeze(tmp, transport=httpx.MockTransport(handle)) as client,
        ):
            client.on_wait = notices.append
            self.assertFalse(client.speak("你好。", "自然", seed=1)[1]["cached"])
            self.assertTrue(client.speak("你好。", "自然", seed=1)[1]["cached"])
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(notices), 2)
            self.assertEqual(wait.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "422") as err:
                client.speak("你好。", "自然", seed=2)
            self.assertNotIn("private response", str(err.exception))
            self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
