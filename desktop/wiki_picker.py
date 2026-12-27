"""Browse the bundled casting catalog and import a clip into VoiceBank."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
)
from studio_data import ASSETS


def catalog_root(bank):
    """A user-supplied catalog is optional. Keep existing source and bundled layouts."""
    for root in (bank.root.parent / "角色音色库", ASSETS.parent.parent / "角色音色库",
                 ASSETS / "wiki_voices"):
        if (root / "catalog.json").is_file():
            return root
    return None


def browse_wiki(parent, bank):
    root = catalog_root(bank)
    if root is None:
        QMessageBox.information(
            parent, "未配置角色音色库",
            "可直接导入本人或获授权的录音，也可将已获授权的角色音色库放到作品库下。"
        )
        return
    try:
        records = json.loads((root / "catalog.json").read_text("utf-8"))
    except (OSError, ValueError) as exc:
        QMessageBox.warning(parent, "无法打开角色音色库", str(exc))
        return
    dialog = QDialog(parent)
    dialog.setWindowTitle("观测枢角色音色库")
    dialog.resize(820, 620)
    layout = QVBoxLayout(dialog)
    search = QLineEdit(placeholderText="搜索角色名")
    cast = QListWidget()
    cast.setIconSize(QSize(44, 44))
    lang = QComboBox()
    clips = QListWidget()
    text = QLabel()
    text.setWordWrap(True)
    text.setTextFormat(Qt.PlainText)
    columns = QHBoxLayout()
    left, right = QVBoxLayout(), QVBoxLayout()
    left.addWidget(search)
    left.addWidget(cast)
    right.addWidget(lang)
    right.addWidget(clips)
    right.addWidget(text)
    columns.addLayout(left, 1)
    columns.addLayout(right, 2)
    layout.addLayout(columns)
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    listen = buttons.addButton("试听", QDialogButtonBox.ActionRole)
    add = buttons.addButton("加入参考语音库", QDialogButtonBox.ActionRole)
    layout.addWidget(buttons)
    player = QMediaPlayer(dialog)
    output = QAudioOutput(dialog)
    player.setAudioOutput(output)
    network = QNetworkAccessManager(dialog)
    network.setTransferTimeout(30000)
    busy = False

    def role():
        return records[cast.currentItem().data(Qt.UserRole)] if cast.currentItem() else None

    def clip():
        return role()["clips"][clips.currentItem().data(Qt.UserRole)] if role() and clips.currentItem() else None

    def show_text():
        c = clip()
        text.setText(c["text"] if c else "")
        listen.setEnabled(bool(c))
        add.setEnabled(bool(c) and not busy)

    def show_clips():
        clips.clear()
        for i, c in enumerate((role() or {}).get("clips", [])):
            if c["language"] == lang.currentText():
                item = QListWidgetItem(c["title"] + ("　· 本地" if c.get("file") else ""))
                item.setData(Qt.UserRole, i)
                clips.addItem(item)
        clips.setCurrentRow(0)
        show_text()

    def show_languages():
        lang.blockSignals(True)
        lang.clear()
        lang.addItems(list(dict.fromkeys(c["language"] for c in (role() or {}).get("clips", []))))
        if lang.findText("汉语") >= 0:
            lang.setCurrentText("汉语")
        lang.blockSignals(False)
        show_clips()

    def show_cast():
        cast.clear()
        for i, r in enumerate(records):
            if search.text().strip() in r["name"]:
                item = QListWidgetItem(QIcon(str(root / r["portrait"])), r["name"])
                item.setData(Qt.UserRole, i)
                cast.addItem(item)
        cast.setCurrentRow(0)

    def preview():
        c = clip()
        if c:
            player.setSource(QUrl.fromLocalFile(str(root / c["file"])) if c.get("file") else QUrl(c["url"]))
            player.play()

    def save(path, name, transcript):
        try:
            bank.add(path, name, transcript)
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(dialog, "导入失败", str(exc))
        else:
            dialog.accept()

    def import_selected():
        nonlocal busy
        c = clip()
        if not c:
            return
        name = " · ".join([role()["name"], c["language"], c["title"]])
        if c.get("file"):
            save(root / c["file"], name, c["text"])
            return
        busy = True
        add.setText("正在下载…")
        show_text()
        reply = network.get(QNetworkRequest(QUrl(c["url"])))
        def finished():
            nonlocal busy
            busy = False
            add.setText("加入参考语音库")
            show_text()
            if dialog.isVisible():
                if reply.error() != QNetworkReply.NetworkError.NoError:
                    QMessageBox.warning(dialog, "下载失败", reply.errorString())
                else:
                    with TemporaryDirectory() as folder:
                        path = Path(folder) / "reference.mp3"
                        path.write_bytes(bytes(reply.readAll()))
                        save(path, name, c["text"])
            reply.deleteLater()
        reply.finished.connect(finished)

    search.textChanged.connect(show_cast)
    cast.currentRowChanged.connect(show_languages)
    lang.currentIndexChanged.connect(show_clips)
    clips.currentRowChanged.connect(show_text)
    listen.clicked.connect(preview)
    add.clicked.connect(import_selected)
    buttons.rejected.connect(dialog.reject)
    show_cast()
    dialog.exec()
    player.stop()
