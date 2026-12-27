"""Headless Windows regression tests. Remote calls are replaced with local fixtures."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import numpy as np
import services
import main
from studio_data import read, save, DEFAULTS, new_project, snapshot, tutorial_project


def test_worker_modes(root):
    source = tutorial_project()
    story = services.engine_story(source)

    active_settings = []

    def loop(**kw):
        active_settings.append(kw["active_revision"])
        assert kw["evaluator_model"] == DEFAULTS["evaluator"]
        assert kw["writer_model"] == DEFAULTS["writer"]
        for accepted, score in [(True, 3.8), (False, 3.2)]:
            kw["on_iteration"](
                SimpleNamespace(
                    story=story,
                    accepted=accepted,
                    decision="offline",
                    iteration=1 if accepted else 2,
                    evaluation=SimpleNamespace(
                        overall_score=score, as_dict=lambda: dict(overall_score=score)
                    ),
                )
            )
        return SimpleNamespace(passed=False, stop_reason="offline")

    def job(p, mode, engine=None):
        path = root / (mode + ".json")
        config = dict(DEFAULTS, tts_engine=engine or DEFAULTS["tts_engine"])
        save(path, dict(project=p, mode=mode, config=config, index=-1))
        services.worker(path)
        res = read(path.with_suffix(".state"))
        assert res.get("done"), res.get("message")
        return res

    with (
        patch("services.connect") as mock,
        patch("audio_drama.generator.generate_story", return_value=(story,)),
        patch("audio_drama.orchestrator.run_loop", side_effect=loop),
    ):
        p = new_project("测试作品")
        p["auto_review"] = False
        draft = job(p, "generate")["project"]
        assert len(draft["history"]) == 1 and mock.call_count == 1
        p["auto_review"] = True
        auto = job(p, "generate")["project"]
        assert len(auto["history"]) == 3 and not auto["history"][-1]["accepted"]
        for mode in ("check", "optimize"):
            reviewed = job(draft, mode)["project"]
            assert reviewed["history"][-1]["accepted"] == False
        assert active_settings == [True, False, True]
        draft["active_revision"] = False
        job(draft, "optimize")
        assert active_settings[-1] is False
        with (
            patch(
                "emotion_arc.arc_predictor.predict_emotion_arc",
                return_value=SimpleNamespace(as_dict=lambda: source["arc"]),
            ),
            patch(
                "emotion_arc.performance_plan.build_performance_plan",
                return_value=source["plan"],
            ) as director,
        ):
            from emotion_arc.breeze_acting import prepare_plan
            from emotion_arc.voice_scene import scene_rows, analyze
            scenes = analyze(scene_rows(story))
            assert DEFAULTS["tts_engine"] == "breeze"
            planned = job(source, "direct")["project"]
            assert planned["plan"] == prepare_plan(source["plan"], scenes)
            assert planned["arc"] == source["arc"]
            assert director.call_args.kwargs["arc"] is not None
            assert director.call_args.kwargs["voice_scenes"] == scenes
            # A cloud job keeps the original plan and must not select the local adapter.
            assert job(source, "direct", "doubao")["project"]["plan"] == source["plan"]
            assert "voice_scenes" not in director.call_args.kwargs
    with (
        patch("services.credential", return_value="fixture"),
        patch(
            "dialogue.audition_backends.synthesize",
            return_value=(
                np.random.default_rng(77).normal(0, 0.03, 32000).astype("float32"),
                32000,
            ),
        ),
    ):
        sample = job(
            dict(text="测试", voice=next(iter(source["voices"].values()))), "test_voice", "doubao"
        )
        assert Path(sample["audio"]).is_file()
    from exports import editorial_notes, report

    single = draft["history"][-1]["evaluation"]
    single["fact_audit"] = dict(edit_plan=dict(editor=dict(feedback="交代<选择>", acceptance_check="听得出谁留下")))
    single["revision_review"] = dict(editorial_review=dict(
        outcome="improved", verified_gain=False, reason="缺少前后对照",
        previous_refs=[dict(segment_id="s1", quote="我走。")],
        candidate_refs=[dict(segment_id="s2", quote="我留。")]))
    html = editorial_notes(single)
    assert "改善证据不足" in html and "交代&lt;选择&gt;" in html
    assert "我留。" in html and "我走。" in html and html in report(draft)
    print("PASS: generation, optional review, active editor evidence, decisions, direction, voice preview")


def test_project_roundtrip(root):
    from studio_data import imported, bounds

    path = root / "full-project.json"
    original = tutorial_project()
    original.update(target=900, low=800, high=1000, active_revision=False, stop="编辑建议停笔",
                    models=dict(writer="writer", evaluator="reader"))
    save(path, original)
    project = imported(path)
    assert bounds(project) == (800, 1000)
    assert project["stop"] == original["stop"] and project["models"] == original["models"]
    assert project["active_revision"] is False and not project["audio"]
    assert project["history"] == original["history"] and project["story"] == original["story"]
    legacy = dict(original)
    for k in ("high", "low", "active_revision", "stop", "models"):
        legacy.pop(k)
    save(path, legacy)
    assert bounds(imported(path)) == (810, 990)
    assert imported(path)["active_revision"] is True
    for low, high in [(1001, 1000), ("800", 1000), (0, 1000), (True, 1000)]:
        save(path, dict(original, low=low, high=high))
        try:
            imported(path)
        except ValueError as exc:
            assert "上下限" in str(exc)
        else:
            raise AssertionError("invalid bounds imported")
    print("PASS: imported bounds, stopping reason, model names, old project defaults")


def test_quote_and_preview(root):
    """Exercise the worker bridge without an active voice model."""
    from local_speech import VoiceBank, LocalRequests
    from studio_flow import speakers, voice_gaps
    from studio_data import imported, digest
    from emotion_arc.performance_plan import build_performance_plan
    from dialogue.doubao_tts import write_wav

    root.mkdir()
    p = imported(Path(__file__).resolve().parents[1] / "docs/examples/voice_check.json")
    p["plan"] = build_performance_plan(services.engine_story(p), p["voices"], contextual=False)
    bank = VoiceBank(root)
    assert list(voice_gaps(p, DEFAULTS, bank)) == speakers(p)
    assert list(voice_gaps(p, DEFAULTS, bank, 2)) == ["阿青"]
    assert not voice_gaps(p, dict(tts_engine="doubao"), bank)
    samples = (.12 * np.sin(np.arange(32000) * .11)).astype("float32")
    recording = root / "ref.wav"
    write_wav(recording, samples)
    key = bank.add(recording, "测试", "")
    p["local_voices"]["阿青"] = key
    assert "原文" in voice_gaps(p, DEFAULTS, bank, 2)["阿青"]
    bank.edit(key, "测试", "测试音")
    assert not voice_gaps(p, DEFAULTS, bank, 2)
    assert len(voice_gaps(p, DEFAULTS, bank)) == 2
    with patch("dialogue.breeze.Breeze") as service:
        service.return_value.__enter__.return_value.model = "offline"
        folder = root / "test-work"
        path = folder / "jobs" / "estimate.json"
        for speaker in speakers(p):
            p["local_voices"][speaker] = key
        save(path, dict(mode="estimate", project=p, config=DEFAULTS, index=-1))
        services.worker(path)
        first = read(path.with_suffix(".state"))
        assert first.get("done") and first["estimate"]["count"] == 6, first
        service.return_value.__enter__.return_value.speak.assert_not_called()
        local = LocalRequests(DEFAULTS, root, p["local_voices"])
        def synthesize(requests, on_clip, progress):
            for i, _ in enumerate(requests):
                on_clip(i, samples)
        local.infer = synthesize
        def ignore(*_):
            pass
        services.render(p, folder, -1, ignore, local_requests=local)
        services.worker(path)
        assert read(path.with_suffix(".state"))["estimate"]["count"] == 0
        p["plan"][2]["speed"] = 1.05
        assert services.estimate_render(p, folder, DEFAULTS)["count"] == 1
        f = folder / "cache" / (digest(local.make(p["plan"][0])) + ".wav")
        f.write_bytes(b"corrupt")
        assert services.estimate_render(p, folder, DEFAULTS)["count"] == 2
        bank.path(key).unlink()
        assert "缺失" in voice_gaps(p, DEFAULTS, bank, 2)["阿青"]
    print("PASS: missing voices, transcripts, preflight, cache parity, edits and corrupt wave")


def test_ui(root):
    app = main.QApplication.instance() or main.QApplication([])
    win = main.Window(root)
    app.processEvents()
    points = [(0, 3.75, True), (1, 4.375, False), (2, 4.0, True), (3, 3.25, False)]
    assert list(main.retained_path(points)) == [3.75, 3.75, 4.0, 4.0]
    # Scores below are local UI test values only. No score is installed in a user's library.
    p = tutorial_project()
    p.pop("tutorial")
    snapshot(p, "第 1 轮", dict(overall_score=3.75))
    p["story"]["segments"][0]["text"] = "请从这里开始。"
    p["plan"] = []
    ref = dict(segment_id=p["story"]["segments"][0]["segment_id"], quote="请从这里开始。")
    issue = dict(severity="minor", evidence=ref["quote"], evidence_refs=[ref], action="复核")
    snapshot(p, "第 2 轮", dict(overall_score=4.0, issues=[issue]))
    case_key = win.lib.store(p)
    win.open(case_key)
    from studio_data import current_score
    original = current_score(win.p)
    assert original is not None
    win.fields["auto_review"].setChecked(False)
    assert current_score(win.p) == original
    brief = win.p["requirements"]
    win.fields["requirements"].appendPlainText("这是新增的验收条件")
    assert current_score(win.p) is None
    status, _, route = win.grade.text().partition("·")
    assert status.strip() == "当前稿待评审"
    assert route.strip() == "下次评审用" + win.route_label("evaluator")
    win.go(3)
    assert "历史稿" in win.delta.text()
    win.open_tutorial()
    win.go(6)
    win.start("render")
    assert win.proc is None and win.stack.currentIndex() == 5
    assert "参考音色" in win.message.text()
    win.roles.setCurrentRow(0)
    with patch.object(win, "start") as start_design:
        win.design_reference()
        start_design.assert_called_once_with("test_design")
        assert win.design_actor.get("narration")
    win.open(case_key)
    grid = win.fields["requirements"]
    grid.setCurrentCell(grid.rowCount() - 1, 0)
    with patch("main.ask", return_value=True):
        win.remove_req()
    assert win.p["requirements"] == brief
    assert current_score(win.p) == original
    assert win.fields["active_revision"].isChecked()
    win.fields["active_revision"].setChecked(False)
    assert win.p["active_revision"] is False
    win.fields["active_revision"].setChecked(True)
    win.go(3)
    ref = win.p["history"][2]["evaluation"]["issues"][0]["evidence_refs"][0]
    win.locate(main.QUrl("ref:" + ref["segment_id"]))
    assert (
        win.stack.currentIndex() == 2
        and win.p["story"]["segments"][win.rows.currentRow()]["segment_id"]
        == ref["segment_id"]
    )
    win.go(4)
    # Compare the first and last reviewed snapshots of the same batch.
    win.before.setCurrentIndex(1)
    win.after.setCurrentIndex(2)
    with patch(
        "main.QFileDialog.getSaveFileName",
        return_value=(str(root / "compare.html"), ""),
    ):
        win.export_diff()
    assert "+0.250" in (root / "compare.html").read_text("utf8")
    win.after.setCurrentIndex(0)
    with patch("main.ask", return_value=True):
        win.restore()
    assert win.p["story"] == win.p["history"][0]["story"]
    win.go(7)
    assert win.evaluation_route.currentData() == "codex" and win.route_label("evaluator") == "Codex 账号"
    assert win.inputs["evaluator"][1].isHidden()
    win.evaluation_route.setCurrentIndex(win.evaluation_route.findData("api"))
    assert not win.inputs["evaluator"][1].isHidden()
    win.inputs["evaluator"][0].setText("existing-evaluator")
    win.inputs["evaluator"][1].setText("https://review.example/v1")
    win.inputs["evaluator"][2].setText("fixture")
    with patch("main.credential") as put:
        win.save_settings()
        put.assert_called_once()
    assert "fixture" not in win.configfile.read_text("utf8")
    assert read(win.configfile)["evaluator_route"] == "api"
    win.evaluation_route.setCurrentIndex(win.evaluation_route.findData("codex"))
    with patch("main.credential") as put:
        win.save_settings()
        put.assert_not_called()
    assert win.cfg["evaluator_api_model"] == "existing-evaluator"
    assert win.cfg["evaluator_url"] == "https://review.example/v1"
    assert win.cfg["evaluator"] == DEFAULTS["evaluator"]
    win.evaluation_route.setCurrentIndex(win.evaluation_route.findData("api"))
    win.save_settings()
    assert win.cfg["evaluator"] == "existing-evaluator"
    win.inputs["writer"][1].setText("http://127.0.0.1:8080/v1")
    win.save_settings()
    assert win.cfg["writer_url"] == "http://127.0.0.1:8080/v1"
    with patch("services.credential", return_value=""), patch.dict("os.environ", ITERDRAMA_WRITER_KEY="cloud"):
        with services.connect("writer", win.cfg) as client:
            assert client.api_key == "local-loopback"
    win.inputs["evaluator"][1].setText("http://invalid.example")
    try:
        win.save_settings()
    except ValueError:
        pass
    else:
        raise AssertionError("insecure URL")
    win.defaults()
    assert win.evaluation_route.currentData() == "codex" and not win.inputs["evaluator"][1].text()
    assert win.cfg["evaluator_route"] == "api"
    win.save_settings()
    assert read(win.configfile)["evaluator_route"] == "codex"
    win.home()
    win.lib.archive(case_key, True)
    win.tab(2)
    assert win.grid.count() == 1
    win.lib.archive(case_key, False)
    for i in range(7):
        win.lib.store(new_project(f"分页测试 {i}"))
    win.tab(0)
    win.turn(1)
    assert win.offset == 6
    win.open_tutorial()
    win.go(6)
    assert not win.play_btn.isEnabled() and not win.p["audio"]
    assert win.p["plan"] and win.p["history"] and not win.p["arc"]
    assert "按文本长度预览" in win.sub[6].text()
    with patch("main.QFileDialog.getSaveFileName", return_value=("", "")) as dialog:
        win.export_file()
        filters = dialog.call_args.args[-1]
        assert not any("*." + fmt in filters for fmt in ("wav", "mp3", "srt"))
        assert all("*." + fmt in filters for fmt in ("json", "docx", "txt", "html"))
    win.sfilter.setCurrentIndex(1)
    assert any(win.audio_rows.item(i).isHidden() for i in range(win.audio_rows.count()))
    win.close()
    win.lib.db.close()
    print("PASS: evidence, comparison, restoration, settings, archive, paging, filter")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_worker_modes(Path(tmp))
        test_project_roundtrip(Path(tmp))
        test_quote_and_preview(Path(tmp) / "quote")
        test_ui(Path(tmp))
