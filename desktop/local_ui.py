"""Local cloning model and reference library dialogs."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QCheckBox,
    QDialogButtonBox,
    QFormLayout,
    QComboBox,
    QPlainTextEdit,
    QVBoxLayout,
    QLineEdit,
    QFileDialog,
    QHBoxLayout,
    QWidget,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
)
from forms import button, label
from wiki_picker import browse_wiki
from local_speech import ENGINES, validate_settings, validate_review


def clone_settings(parent, cfg):
    dialog = QDialog(parent)
    dialog.setWindowTitle("语音后端与模型路径")
    dialog.setMinimumWidth(610)
    box = QVBoxLayout(dialog)
    form = QFormLayout()
    box.addLayout(form)
    backend = QComboBox()
    for k, title in ENGINES.items():
        backend.addItem(title, k)
    backend.setCurrentIndex(max(0, backend.findData(cfg.get("tts_engine", "breeze"))))
    form.addRow("语音合成方式", backend)
    endpoint = QLineEdit(cfg.get("breeze_url", "http://127.0.0.1:7860"))
    form.addRow("Breeze 本机服务地址", endpoint)
    fields = {}

    def path_field(key, title, kind):
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(cfg.get(key, ""))
        edit.setCursorPosition(0)
        edit.setToolTip(edit.text())
        edit.textChanged.connect(edit.setToolTip)
        row.addWidget(edit, 1)

        def browse():
            path = (
                QFileDialog.getExistingDirectory(dialog, title, edit.text())
                if kind == "dir"
                else QFileDialog.getOpenFileName(
                    dialog,
                    title,
                    edit.text(),
                    "Python 程序 (*.exe)" if kind == "exe" else "Python 适配器 (*.py)",
                )[0]
            )
            if path:
                edit.setText(path)

        row.addWidget(button("浏览", browse))
        form.addRow(title, widget)
        fields[key] = (widget, edit)

    path_field("tts_model_dir", "模型权重目录", "dir")
    path_field("tts_python", "模型环境的 python.exe", "exe")
    path_field("tts_adapter", "本地适配器脚本", "py")
    enabled = QCheckBox("整剧合成后核对台词，按需重配并复检")
    enabled.setChecked(cfg.get("quality_enabled") is True)
    form.addRow("配音质检", enabled)
    path_field("asr_python", "FunASR 的 python.exe", "exe")
    path_field("asr_model_dir", "SenseVoiceSmall 目录", "dir")
    rounds = QComboBox()
    rounds.addItem("1 轮", 1)
    rounds.addItem("最多 2 轮", 2)
    rounds.setCurrentIndex(0 if cfg.get("quality_rounds", 2) == 1 else 1)
    form.addRow("单段重配上限", rounds)
    hint = label("", "muted")
    box.addWidget(hint)

    def update():
        key = backend.currentData()
        index = key in {"index_tts2", "breeze"}
        form.setRowVisible(endpoint, key == "breeze")
        form.setRowVisible(enabled, index)
        form.setRowVisible(rounds, index and enabled.isChecked())
        for field, (widget, _) in fields.items():
            visible = key not in ("doubao", "breeze") and (field != "tts_adapter" or key == "custom")
            if field.startswith("asr_"):
                visible = index and enabled.isChecked()
            form.setRowVisible(widget, visible)
        hint.setText(
            {
                "breeze": "先启动本机 Breeze TTS 2 服务，再为旁白和角色选择带准确文字稿的参考音。逐句计划转换为中文演绎指令。质检可选用本机 SenseVoiceSmall。",
                "doubao": "使用系统设置中保存的豆包凭据。",
                "index_tts2": "选择 IndexTTS2 的 checkpoints 和对应环境。质检使用本机 SenseVoiceSmall，在 CPU 上核对普通话台词。保留原版，单句试听不触发整剧复检。",
                "qwen_base": "选择含 config.json 和 speech_tokenizer 的 Base 权重目录，以及已安装 qwen-tts 的 Python 环境。使用模型支持的参考音色克隆；停顿由工作台控制。",
                "custom": "选择你信任的本机脚本。它会在所选 Python 环境执行，接口见随安装包提供的《本地语音克隆》说明。",
            }[key]
        )

    enabled.toggled.connect(update)
    backend.currentIndexChanged.connect(update)
    update()
    buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    buttons.button(QDialogButtonBox.Save).setText("保存语音配置")
    buttons.button(QDialogButtonBox.Cancel).setText("取消")
    result = {}

    def apply():
        settings = {k: w.text().strip() for k, (_, w) in fields.items()}
        settings = {
            k: str(Path(v).expanduser().resolve()) if v else ""
            for k, v in settings.items()
        }
        settings["tts_engine"] = backend.currentData()
        settings["breeze_url"] = endpoint.text().strip()
        settings.update(
            quality_enabled=enabled.isChecked(), quality_rounds=rounds.currentData()
        )
        try:
            validate_settings(settings)
            validate_review(settings)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(dialog, "请检查模型路径", str(exc))
            return
        result.update(settings)
        dialog.accept()

    buttons.accepted.connect(apply)
    buttons.rejected.connect(dialog.reject)
    box.addWidget(buttons)
    return result if dialog.exec() else None


def manage_bank(parent, bank):
    from emotion_arc.breeze_cast import AGES, GENDERS, label as voice_label
    dialog = QDialog(parent)
    dialog.setWindowTitle("参考语音库")
    dialog.setMinimumSize(580, 450)
    box = QVBoxLayout(dialog)
    box.addWidget(label("参考语音库", "h2"))
    box.addWidget(
        label(
            "导入本人或获授权的单人录音。建议截取清晰的 3–15 秒；Breeze TTS 2 必须填写与录音一致的文字稿。",
            "muted",
        )
    )
    listing = QListWidget()
    box.addWidget(listing, 1)

    def reload():
        listing.clear()
        for k, v in bank.entries().items():
            it = QListWidgetItem(
                f"{v['name']}　·　{voice_label(v)}　·　{v['seconds']:.1f} 秒\n"
                + (v["transcript"] or "仅音色参考")
            )
            it.setData(Qt.UserRole, k)
            listing.addItem(it)

    def import_audio():
        path, _ = QFileDialog.getOpenFileName(
            dialog, "导入参考录音", "", "参考录音 (*.wav *.flac *.ogg)"
        )
        if not path:
            return
        edit_form(path, None)

    def pick_wiki():
        browse_wiki(dialog, bank)
        reload()

    def edit_selected():
        if listing.currentItem():
            edit_form(None, listing.currentItem().data(Qt.UserRole))

    def edit_form(path, key):
        entry = bank.entries().get(key, {})
        editor = QDialog(dialog)
        editor.setWindowTitle("编辑参考音色" if key else "导入参考音色")
        editor.setMinimumWidth(430)
        fields = QFormLayout(editor)
        name = QLineEdit(entry["name"] if key else Path(path).stem)
        transcript = QPlainTextEdit()
        fields.addRow("名称", name)
        age, gender = QComboBox(), QComboBox()
        for box, attr, choices in [(age, "age_band", AGES), (gender, "gender", GENDERS)]:
            for code, caption in choices.items():
                box.addItem(caption, code)
            box.setCurrentIndex(max(0, box.findData(entry.get(attr, "unknown"))))
        fields.addRow("听感年龄", age)
        fields.addRow("声线", gender)
        fields.addRow("录音原文（Breeze 必填）", transcript)
        transcript.setPlainText(entry.get("transcript", ""))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        fields.addRow(buttons)

        def apply():
            try:
                meta = dict(age_band=age.currentData(), gender=gender.currentData())
                if key:
                    bank.edit(key, name.text(), transcript.toPlainText(), **meta)
                else:
                    bank.add(path, name.text(), transcript.toPlainText(), **meta)
            except (RuntimeError, ValueError, OSError) as exc:
                QMessageBox.warning(editor, "保存失败", str(exc))
                return
            editor.accept()

        buttons.accepted.connect(apply)
        buttons.rejected.connect(editor.reject)
        if editor.exec():
            reload()

    def remove():
        it = listing.currentItem()
        if not it:
            return
        if (
            QMessageBox.question(
                dialog,
                "移除参考音色",
                "引用此录音的角色需要重新选择参考音色。确定移除库内副本？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            player.stop()
            player.setSource(QUrl())
            try:
                bank.remove(it.data(Qt.UserRole))
            except OSError as exc:
                QMessageBox.warning(dialog, "移除失败", str(exc))
            reload()

    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PySide6.QtCore import QUrl

    player = QMediaPlayer(dialog)
    out = QAudioOutput(dialog)
    player.setAudioOutput(out)

    def listen():
        if listing.currentItem():
            player.setSource(
                QUrl.fromLocalFile(
                    str(bank.path(listing.currentItem().data(Qt.UserRole)))
                )
            )
            player.play()

    actions = QHBoxLayout()
    box.addLayout(actions)
    for title, slot in [
        ("按角色挑选", pick_wiki),
        ("导入录音", import_audio),
        ("编辑", edit_selected),
        ("播放参考录音", listen),
        ("移除", remove),
        ("完成", dialog.accept),
    ]:
        actions.addWidget(button(title, slot))
    reload()
    dialog.exec()
    player.stop()
