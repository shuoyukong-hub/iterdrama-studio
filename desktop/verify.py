"""Offline acceptance tests run with --self-test in a separate temporary library."""

import traceback
from PySide6.QtCore import QTimer
from studio_data import imported, media_file, save, validate
from exports import export


def _open_test_tones(w):
    """Create a separate four-second signal project only in the disposable QA library."""
    import numpy as np
    import soundfile as sf
    from studio_data import new_project, segment

    project = new_project("离线自检 · 测试音")
    project["story"]["segments"] = [segment(f"第 {i} 段测试音") for i in range(1, 5)]
    key = w.lib.store(project)
    folder = w.lib.root / key
    folder.mkdir(exist_ok=True)
    rate = 32000
    t = np.arange(rate) / rate
    samples = np.concatenate([.08 * np.sin(2 * np.pi * hz * t) for hz in (220, 330, 440, 550)])
    sf.write(folder / "qa-tones.wav", samples, rate, subtype="PCM_16")
    project.update(status="离线自检测试音", audio=dict(file="qa-tones.wav", starts=[0, 1000, 2000, 3000],
                                                        duration=4.0, backend="qa"))
    w.lib.store(project, key)
    w.open(key)


def check(w, app):
    qa = w.lib.root / "checks"
    qa.mkdir(exist_ok=True)

    def snap(name):
        app.processEvents()
        w.grab().save(str(qa / (name + ".png")))

    try:
        w.resize(1520, 980)
        w.tab(0)
        snap("home")
        w.open_tutorial()
        case_key = w.key
        w.rows.setCurrentRow(2)
        w.rows.scrollToItem(w.rows.item(2), w.rows.ScrollHint.PositionAtCenter)
        for i in [1, 2, 3, 4, 5, 7]:
            w.go(i)
            snap(str(i))
        w.open(case_key)
        w.go(6)
        w.rows.setCurrentRow(4)
        snap("6")
        w.resize(1100, 690)
        w.open(case_key)
        for i in [1, 2, 3, 4, 5, 6, 7, 0]:
            w.go(i)
            app.processEvents()
            assert (
                w.stack.currentIndex() == i
                and w.stack.widget(i).horizontalScrollBar().maximum() == 0
            )
        w.resize(1520, 980)
        w.home()
        w.search.setText("阿青")
        assert w.grid.count() > 0
        w.search.clear()
        w.create()
        w.fields["title"].setText("测试作品")
        w.fields["premise"].setPlainText("场景测试")
        w.fields["auto_review"].setChecked(False)
        assert w.fields["active_revision"].isChecked()
        w.fields["active_revision"].setChecked(False)
        w.fields["requirements"].appendPlainText("测试条件")
        assert w.p["requirements"] == "测试条件"
        w.go(2)
        w.operate("add")
        w.text.setPlainText("这是第一个片段。")
        c = w.text.textCursor()
        c.setPosition(2)
        w.text.setTextCursor(c)
        w.operate("split")
        assert w.rows.count() == 2
        w.operate("up")
        w.operate("down")
        w.rows.setCurrentRow(0)
        w.operate("merge")
        assert w.rows.count() == 1
        w.bookmark()
        w.text.setPlainText("这是一处改动。")
        w.bookmark()
        w.go(4)
        assert w.anchors and "这是一处改动" in w.compare.toPlainText()
        w.next_change()
        key = w.key
        w.home()
        w.open(key)
        assert w.p["auto_review"] == False and w.p["title"] == "测试作品"
        assert w.p["active_revision"] is False
        w.home()
        w.lib.erase(key)
        w.open(case_key)
        validate(w.p["story"])
        assert w.p["history"]
        w.go(4)
        w.diff()
        snap("diff")
        w.go(3)
        snap("review")
        from PySide6.QtWidgets import QTextBrowser, QComboBox
        def inspect_metrics():
            dialog = app.activeModalWidget()
            versions = dialog.findChild(QComboBox)
            versions.setCurrentIndex(0)
            dialog.grab().save(str(qa / "metrics.png"))
            text = dialog.findChild(QTextBrowser).toPlainText()
            (qa / "metrics.txt").write_text(text, encoding="utf8")
            dialog.accept()
        QTimer.singleShot(200, inspect_metrics)
        w.show_metrics()
        assert "超过 40 字符" in (qa / "metrics.txt").read_text("utf8")
        from local_speech import ENGINES
        from studio_data import ASSETS, read
        from wiki_picker import catalog_root
        catalog = catalog_root(w.bank)
        roles, local_files = [], []
        if catalog is not None:
            roles = read(catalog / "catalog.json")
            local_files = [catalog / c["file"] for role in roles for c in role["clips"] if c.get("file")]
            assert roles and local_files and all(f.is_file() for f in local_files)
        from dialogue.breeze import LOCAL_URL, local_url
        from emotion_arc.breeze_direction import phrases
        from studio_data import DEFAULTS
        assert DEFAULTS["tts_engine"] == "breeze" and "breeze" in ENGINES
        assert str(local_url(DEFAULTS["breeze_url"])).rstrip("/") == LOCAL_URL.rstrip("/")
        demo = dict(text="先等一下。", speaker="甲", speed=1.0,
                    emotion="neutral", intensity=.3, pause_after_s=.2)
        assert phrases(demo)[0]["spoken"] == demo["text"]
        assert "index_tts2" in ENGINES and (ASSETS / "index_backend.py").is_file()
        save(qa / "catalog-check.json", dict(configured=catalog is not None,
                                               roles=len(roles), clips=len(local_files)))
        w.open(case_key)
        validate(w.p["story"])
        assert not w.p["audio"] and not w.play_btn.isEnabled()
        w.go(6)
        w.rows.setCurrentRow(2)
        snap("acting")
        assert not media_file(w.p, w.folder) and not w.play_btn.isEnabled()
        from services import engine_story
        from emotion_arc.performance_plan import validate_plan

        validate_plan(engine_story(w.p), w.p["voices"], w.p["plan"])
        for fmt in ("json", "docx", "txt", "html", "wav", "mp3", "srt"):
            path = qa / ("example." + fmt)
            if fmt in ("wav", "mp3", "srt"):
                try:
                    export(w.p, w.folder, path)
                except ValueError as exc:
                    assert "请先合成" in str(exc) and not path.exists()
                else:
                    raise AssertionError("Missing audio unexpectedly exported")
                continue
            export(w.p, w.folder, path)
            assert path.stat().st_size > 100
        assert read(qa / "example.json")["speakability"]["current"]["segments"] == len(w.p["story"]["segments"])
        assert "可配音性" in (qa / "example.html").read_text("utf8")
        assert imported(qa / "example.json")["story"] == w.p["story"]
        assert len(imported(qa / "example.txt")["story"]["segments"]) == len(
            w.p["story"]["segments"]
        )
        w.open(w.lib.store(w.p))
        w.go(6)
        w.rows.setCurrentRow(
            next(i for i, x in enumerate(w.p["plan"]) if x["speaker"] != "narrator")
        )
        n = w.rows.currentRow()
        speeds = [entry["speed"] for entry in w.p["plan"]]
        assert n == w.act_index == w.audio_rows.currentRow()
        if w.cfg.get("tts_engine") == "breeze":
            assert w.channel_choice.isEnabled()
            w.channel_choice.setCurrentIndex(w.channel_choice.findData("phone"))
            w.save_act()
            assert w.p["plan"][n]["voice_scene"]["channel"] == "phone"
            w.channel_choice.setCurrentIndex(0)
            w.save_act()
            assert not w.p["plan"][n].get("scene_choice")
            snap("channel")
        w.params["speed"].setValue(1.09)
        w.save_act()
        assert abs(w.p["plan"][n]["speed"] - 1.09) < 0.001
        assert all(
            item["speed"] == speeds[j] for j, item in enumerate(w.p["plan"]) if j != n
        )
        # A new workspace has no local references. Exercise both binding stores.
        import numpy as np
        import soundfile as sf
        tone = qa / "routing.wav"
        sf.write(tone, .15 * np.sin(np.arange(24000) * .05), 24000)
        voice = w.bank.add(tone, "本地路由测试 " + w.key, "测试音")
        previous = w.cfg["tts_engine"]
        w.cfg["tts_engine"] = "breeze"
        w.go(5)
        w.profile()
        idx = next(i for i in range(w.voice_list.count())
                   if w.voice_list.item(i).data(256) == voice)
        w.voice_list.setCurrentRow(idx)
        name = w.active_role
        w.apply_voice()
        assert w.p["local_voices"][name] == voice
        w.cfg["tts_engine"] = "doubao"
        w.profile()
        w.voice_list.setCurrentRow(1)
        w.apply_voice()
        assert w.p["voices"][w.active_role] == w.voice_list.currentItem().data(256)
        assert w.p["local_voices"][name] == voice
        w.cfg["tts_engine"] = previous
        w.profile()
        w.go(2)
        w.rows.setCurrentRow(0)
        w.text.setPlainText("离线编辑验证。")
        assert (
            not w.p["audio"]
            and not w.p["arc"]
            and w.p["plan"][0]["text"] == "离线编辑验证。"
        )
        w.commit()
        assert w.lib.load(w.key)["story"]["segments"][0]["text"] == "离线编辑验证。"
        w.lib.erase(w.key)
        w.home()
        w.open_tutorial()
        assert w.stack.currentIndex() == 2
        original = w.key
        w.home()
        w.open_tutorial()
        assert w.key == original
        assert not w.p["arc"] and not w.p["audio"] and not w.play_btn.isEnabled()
        validate(w.p["story"])
        validate_plan(engine_story(w.p), w.p["voices"], w.p["plan"])
        for page in (0, 1, 2, 3, 4, 5, 6, 7):
            if page == 0:
                w.home()
                snap("case0")
                w.open_tutorial()
                continue
            w.go(page)
            if page == 3:
                assert w.score.text() == "暂无评分"
            snap("case" + str(page))
        _open_test_tones(w)
        assert w.key != original and not w.lib.load(original)["audio"]
        w.go(6)
        assert w.play_btn.isEnabled()
        for fmt in ("json", "txt", "docx", "html", "wav", "mp3", "srt"):
            target = qa / ("case." + fmt)
            export(w.p, w.folder, target)
            assert target.stat().st_size > 100
        assert (qa / "case.wav").read_bytes() == media_file(w.p, w.folder).read_bytes()
        assert (qa / "case.srt").read_text("utf-8-sig").count(" --> ") == len(w.p["story"]["segments"])
        expected = int(w.p["audio"]["duration"] * 1000)
        w.output.setMuted(True)
        w.play()

        def finish():
            status = {
                "source": "synthetic_test_tones",
                "duration": w.player.duration(),
                "position": w.player.position(),
                "status": w.player.mediaStatus().name,
            }
            save(qa / "play.json", status)
            ok = abs(status["duration"] - expected) < 10 and status["position"] > 0
            (qa / "result.txt").write_text(
                "OK" if ok else "Playback unavailable", encoding="utf8"
            )
            app.exit(0 if ok else 3)

        QTimer.singleShot(2200, finish)
    except Exception:
        (qa / "result.txt").write_text(traceback.format_exc(), encoding="utf8")
        app.exit(1)
