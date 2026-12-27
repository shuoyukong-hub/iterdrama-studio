"""In-app A/B listening with sample-accurate slices from the two saved masters."""

from __future__ import annotations

import io
import wave
from hashlib import sha256

from forms import ask, button, label
from local_speech import review_enabled
from PySide6.QtCore import QBuffer, QIODevice, Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from studio_data import display
from voice_quality import (
    chosen_round,
    listen_candidate,
    load_report,
    local_choice,
    manual_choice,
    options,
    review,
    select_version,
)

LABELS = {
    "missing": "疑似漏读",
    "pronunciation": "读音",
    "intensity": "强度",
    "tail": "句尾杂音",
    "diction": "咬字",
    "pacing": "句内长停顿",
}


def active_attention(row, choices):
    number = chosen_round(row, choices)
    if number == chosen_round(row, {}):
        return row["attention"]
    flags = review.attention(local_choice(row, number)["evidence"])
    if row["line"].get("changes") and not flags:
        flags.append("请听辨指定词的声调")
    if number and "source_index" not in row and not local_choice(row, number).get("accepted"):
        flags.append("手选了自动回滚的候选，请复听")
    return flags


def describe(row, choices=None):
    base = row["before"]["evidence"]
    linked = row.get("source_index")
    number = chosen_round(row, choices or {})
    result = local_choice(row, number)["evidence"]
    notes = [
        "台词　" + row["line"]["source"],
        "",
        "原版转写　" + (base["asr"]["text"] or "空"),
    ]
    if linked:
        take = f"第 {number} 轮" if number else "原句"
        notes.append(f"录音回放　跟随第 {linked} 段的{take}，换读音或选候选请操作原录音。")
    if row["attempts"] or linked:
        take = f"第 {number} 轮" if number else "原句"
        notes.append(f"当前成品（{take}）　" + result["asr"]["text"])
    if row["line"]["changes"]:
        notes.append(
            "读音提示　"
            + "、".join(
                f"{c['source']} → {c['spoken']}（{c['origin']}）"
                for c in row["line"]["changes"]
            )
        )
    if row["goals"].get("missing"):
        notes.append("待补读　" + "、".join(row["goals"]["missing"]))
    if row["goals"].get("pacing"):
        notes.append(f"句内出现 {row['goals']['pacing']['gap']:.2f} 秒低能量间隔，请核对停顿与换气。")
    if row["goals"].get("diction"):
        notes.append("复听字音　" + "、".join(v["text"] for v in row["goals"]["diction"]))
    if row["goals"].get("intensity"):
        notes.append("强度依据　" + "，".join(row["goals"]["intensity"]["reasons"]))
    for trial in row["attempts"]:
        choice = "采用" if trial["accepted"] else "回滚"
        n = len(trial["requests"])
        old = row["before"]["requests"][0]["performance"]["intensity"]
        new = trial["requests"][0]["performance"]["intensity"]
        head = f"第 {trial['number']} 轮　{choice}　"
        if n > 1:
            head += f"分 {n} 次读　"
        if old != new:
            head += f"强度 {old:g} → {new:g}"
        notes += ["", head, "。".join(trial["reasons"])]
        actual = " ｜ ".join(req["text"] for req in trial["requests"])
        if actual != row["line"]["source"]:
            notes.append("合成输入　" + actual)
        if not trial["accepted"]:
            notes.append("候选转写　" + (trial["evidence"]["asr"]["text"] or "空"))
    attention = active_attention(row, choices or {})
    if attention:
        notes += ["", "请复听　" + "。".join(attention)]
    elif not row["attempts"] and not linked:
        notes += ["", "沿用原句，未触发重配。"]
    return "\n".join(notes)


def slice_wav(folder, report, side, index):
    info = report[side]
    data = (folder / info["file"]).read_bytes()
    if sha256(data).hexdigest() != info["sha256"]:
        raise ValueError("此版本的整剧文件校验失败，请重新合成")
    item = info["records"][index]
    buf = io.BytesIO()
    with wave.open(io.BytesIO(data), "rb") as src, wave.open(buf, "wb") as dst:
        dst.setparams(src.getparams())
        src.setpos(item["start_sample"])
        dst.writeframes(src.readframes(item["samples"]))
    return buf.getvalue()


class ReviewDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("配音质检")
        self.resize(856, 586)
        self.project, self.folder = parent.p, parent.folder
        self.action = None
        self.report = None
        self.buffer = QBuffer(self)
        self.player, self.output = QMediaPlayer(self), QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self.output.setVolume(parent.output.volume())
        self.finished.connect(self.stop)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 18, 22, 16)
        box.setSpacing(12)
        title = QHBoxLayout()
        badge = "已开启" if review_enabled(parent.cfg) else "未开启"
        title.addWidget(label("配音质检", "h2"))
        title.addWidget(label(badge, "badge"))
        title.addStretch()
        title.addWidget(button("模型与质检设置", lambda: self.finish("settings")))
        box.addLayout(title)

        self.tabs = QTabWidget()
        info = self.project.get("audio", {}).get("quality", {})
        hint = "开启后合成整剧，可查看逐段核查、重配、回滚记录并切换播放与导出版本。"
        if info.get("completed"):
            try:
                self.report = load_report(self.project, self.folder)
            except (OSError, ValueError, KeyError) as exc:
                hint = "质检记录无法读取，请重新合成。" + str(exc)[:120]
        elif info.get("error"):
            hint = "上次质检没有完成，已保留原版。" + info["error"]
        if self.report:
            self.build_list(info)
        else:
            box.addWidget(label(hint, "muted"))
        self.build_glossary()
        box.addWidget(self.tabs, 1)
        self.tabs.currentChanged.connect(self.stop)
        bottom = QHBoxLayout()
        bottom.addWidget(
            label(
                "自动核对可能受同音字和识别偏差影响。请复听人名、数字和语气。", "muted"
            ),
            1,
        )
        bottom.addWidget(button("关闭", self.reject))
        box.addLayout(bottom)
        # Enter in the reading editor must not also activate the dialog default.
        for control in self.findChildren(QPushButton):
            control.setAutoDefault(False)
            control.setDefault(False)

    def finish(self, action):
        self.action = action
        self.accept()

    def build_list(self, info):
        page = QWidget()
        box = QVBoxLayout(page)
        self.tabs.addTab(page, "逐段复听")
        s = self.report["summary"]
        titles = {"before": "原版", "after": "质检版", "manual": "手选版"}
        state = titles[info["active"]]
        self.info = info
        if info["active"] == "before":
            self.choices = {str(v["index"]): 0 for v in self.report["rows"]}
        else:
            self.choices = info.get("choices", {}) if info["active"] == "manual" else {}
        count = sum(bool(active_attention(row, self.choices)) for row in self.report["rows"])
        box.addWidget(
            label(
                f"共 {s['total']} 段　触发 {s['flagged']} 段　自动采用 {s['changed']} 段　"
                f"回滚 {s['rejected']} 次　{state} · 建议复听 {count} 段",
                "badge",
            )
        )
        body = QHBoxLayout()
        left = QVBoxLayout()
        self.filter = QComboBox()
        self.filter.addItems(["触发重配", "建议复听", "全部台词"])
        self.listing = QListWidget()
        self.listing.setTextElideMode(Qt.ElideRight)
        self.listing.setMinimumWidth(194)
        self.listing.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("暂无匹配的台词")
        left.addWidget(self.filter)
        left.addWidget(self.listing)
        body.addLayout(left, 3)
        body.addWidget(self.detail, 7)
        box.addLayout(body, 1)
        buttons = QHBoxLayout()
        self.controls = [
            button("听原句", lambda: self.play("before")),
            button("听手选句" if info["active"] == "manual" else "听保留句",
                   lambda: self.play("manual" if info["active"] == "manual" else "after"), "accent"),
        ]
        for ctl in self.controls:
            buttons.addWidget(ctl)
        buttons.addWidget(button("停止", self.stop, "plain"))
        self.focus_reading = button("本句读音", self.edit_line_reading)
        buttons.addWidget(self.focus_reading)
        buttons.addStretch()
        self.versions = QComboBox()
        for name, title in titles.items():
            if name != "manual" or "manual" in info:
                self.versions.addItem(title, name)
        self.versions.setCurrentIndex(self.versions.findData(info["active"]))
        buttons.addWidget(self.versions)
        buttons.addWidget(
            button("切换整剧", lambda: self.use(self.versions.currentData()))
        )
        box.addLayout(buttons)
        picks = QHBoxLayout()
        self.takes = QComboBox()
        self.takes.currentIndexChanged.connect(self.stop)
        self.try_take = button("听候选", lambda: self.play("candidate"))
        self.choose_take = button("手动选用本句", self.pick)
        picks.addWidget(self.takes, 1)
        picks.addWidget(self.try_take)
        picks.addWidget(self.choose_take)
        picks.addWidget(label("手选版单独保存，自动判断保留。", "muted"))
        box.addLayout(picks)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.listing.currentRowChanged.connect(self.select)
        self.filter.setCurrentIndex(0 if s["flagged"] else 1 if count else 2)
        self.refresh()

    def refresh(self):
        self.stop()
        self.listing.clear()
        self.indices = []
        mode = self.filter.currentIndex()
        for i, row in enumerate(self.report["rows"]):
            attention = active_attention(row, self.choices)
            if (mode == 0 and not row["goals"]) or (mode == 1 and not attention):
                continue
            status = (
                f"回放第 {row['source_index']} 段"
                if "source_index" in row
                else "手选"
                if self.info["active"] == "manual" and str(row["index"]) in self.choices
                else "原句"
                if self.info["active"] == "before"
                else "采用"
                if row["accepted_round"]
                else "回滚"
                if row["attempts"]
                else "原句"
            )
            kind = "、".join(LABELS.get(k, k) for k in row["goals"])
            self.indices.append(i)
            self.listing.addItem(
                f"{row['index']:02d}　{display(row['speaker'])}　{status}\n"
                + (kind or row["line"]["source"][:15])
            )
        self.listing.setCurrentRow(0 if self.indices else -1)
        self.select(self.listing.currentRow())

    def select(self, i):
        self.stop()
        for ctl in self.controls:
            ctl.setEnabled(i >= 0)
        self.focus_reading.setEnabled(i >= 0)
        self.takes.clear()
        if i >= 0:
            row = self.report["rows"][self.indices[i]]
            note = describe(row, self.choices)
            if "source_index" in row:
                self.takes.addItem(f"第 {row['source_index']} 段 · 原句回放", 0)
                for n in range(1, len(row["derived"]) + 1):
                    self.takes.addItem(f"第 {row['source_index']} 段 · 第 {n} 轮回放", n)
            else:
                self.takes.addItem("原句", 0)
            for a in row["attempts"]:
                self.takes.addItem(
                    f"第 {a['number']} 轮 · "
                    + ("自动采用" if a["accepted"] else "自动回滚"),
                    a["number"],
                )
            self.takes.setCurrentIndex(chosen_round(row, self.choices))
            self.detail.setPlainText(note)
        else:
            self.detail.clear()
        for ctl in (self.try_take, self.takes):
            ctl.setEnabled(self.takes.count() > 1)
        self.choose_take.setEnabled(i >= 0 and self.takes.count() > 1 and "source_index" not in row)

    def pick(self):
        self.stop()
        index = self.indices[self.listing.currentRow()]
        number = self.takes.currentData()
        if not ask(
            self,
            "手动选择第 " + str(index + 1) + " 段",
            "确定使用「"
            + self.takes.currentText()
            + "」？请先听清字音与语气。手选音轨会成为当前成品，原版和自动质检版仍保留。",
        ):
            return
        try:
            manual_choice(self.project, self.folder, index, number)
        except (OSError, RuntimeError, ValueError) as exc:
            return QMessageBox.warning(self, "无法手选", str(exc))
        self.finish("version")

    def stop(self, *_):
        self.player.stop()
        self.player.setSource(QUrl())
        self.buffer.close()

    def play(self, side):
        self.stop()
        try:
            index = self.indices[self.listing.currentRow()]
            data = (
                listen_candidate(
                    self.folder, self.report, index, self.takes.currentData()
                )
                if side == "candidate"
                else slice_wav(self.folder, self.info if side == "manual" else self.report, side, index)
            )
            self.buffer.setData(data)
            self.buffer.open(QIODevice.ReadOnly)
            self.player.setSourceDevice(self.buffer, QUrl("file:///iterdrama.wav"))
            self.player.play()
        except (OSError, ValueError, wave.Error) as exc:
            QMessageBox.warning(self, "无法播放", str(exc))

    def use(self, side):
        try:
            select_version(self.project, self.folder, side)
        except (OSError, ValueError) as exc:
            return QMessageBox.warning(self, "无法切换", str(exc))
        self.finish("version")

    def build_glossary(self):
        opts = options(self.project)
        page = QWidget()
        self.glossary_tab = self.tabs.addTab(page, "本剧读音")
        box = QVBoxLayout(page)
        self.reading_plan = self.project.get("plan") or self.project.get(
            "story", {}
        ).get("segments", [])
        box.addWidget(
            label(
                "用同音汉字标注。如需原词重读，可填“回家=回家”。@2 只改第 2 段，@2,15 指定多段，不标段号则用于全剧。正文和字幕保持原样。",
                "muted",
            )
        )
        add = QHBoxLayout()
        self.scope = QComboBox()
        self.scope.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.scope.setMinimumContentsLength(13)
        self.scope.addItem("全剧 · 所有匹配位置", 0)
        for i, row in enumerate(self.reading_plan, 1):
            self.scope.addItem(
                f"{i:02d}　{display(row.get('speaker', ''))}　{row['text'][:32]}", i
            )
            self.scope.setItemData(i, row["text"], Qt.ToolTipRole)
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("例如　林晓=林小　或　li=梨")
        self.insert_reading = button("添加读音", self.add_rule)
        add.addWidget(self.scope, 5)
        add.addWidget(self.entry, 4)
        add.addWidget(self.insert_reading)
        box.addLayout(add)
        self.editor = QPlainTextEdit(opts["glossary"])
        self.editor.setPlaceholderText("@2 林晓=林小\n@5,7 liyuan=梨园\n银行=银航")
        self.editor.setMaximumHeight(165)
        box.addWidget(self.editor, 1)
        self.infer = QCheckBox("从剧本中推断明确讨论过、用引号标注的拼音")
        self.infer.setChecked(opts["infer"])
        box.addWidget(self.infer)
        self.hint = label("", "muted")
        self.hint.setTextFormat(Qt.PlainText)
        self.hint.setWordWrap(True)
        box.addWidget(self.hint)
        bar = QHBoxLayout()
        bar.addStretch()
        bar.addWidget(button("保存读音，供下次合成使用", self.save_options, "accent"))
        box.addLayout(bar)
        self.infer.toggled.connect(self.update_hint)
        self.editor.textChanged.connect(self.update_hint)
        self.entry.returnPressed.connect(self.add_rule)
        self.update_hint()

    def edit_line_reading(self):
        i = self.listing.currentRow()
        if i < 0:
            return
        row = self.report["rows"][self.indices[i]]
        self.scope.setCurrentIndex(row.get("source_index", row["index"]))
        self.tabs.setCurrentIndex(self.glossary_tab)
        self.entry.setFocus()

    def add_rule(self):
        value = self.entry.text().strip()
        if not value or not self.reading_plan:
            self.hint.setText("请先准备台词并填写读音，例如 林晓=林小")
            return False
        n = self.scope.currentData()
        if value.startswith(("@", "#")):
            self.hint.setText(
                "上方输入框只填读音。要同时指定多段，请直接编辑下方列表。"
            )
            return False
        text = self.editor.toPlainText().strip()
        new = ("\n" if text else "") + (f"@{n} " if n else "") + value
        if not self.update_hint(candidate=text + new):
            return False
        self.editor.setPlainText(text + new)
        self.entry.clear()
        return True

    def update_hint(self, *args, candidate=None):
        try:
            text = self.editor.toPlainText() if candidate is None else candidate
            lines, self.pins = review.compile_readings(
                self.reading_plan, text, self.infer.isChecked()
            )
            prior = {}
            for n, row in enumerate(self.reading_plan, 1):
                scene = row.get("voice_scene", {})
                if scene.get("channel") == "record":
                    prior[scene["segment_id"]] = n
                source = prior.get(row.get("replay_of"))
                if source and str(n) in self.pins and lines[n - 1] != lines[source - 1]:
                    raise ValueError(f"第 {n} 段为录音回放，请在第 {source} 段设置读音")
            hits = []
            inferred = set()
            for n, line in enumerate(lines, 1):
                for c in line["changes"]:
                    if c["origin"] == "作品发音表":
                        hits.append(n)
                    else:
                        inferred.add(c["source"] + " → " + c["spoken"])
            ids = sorted(set(hits))
            info = []
            if ids:
                nums = "、".join(map(str, ids[:16])) + ("…" if len(ids) > 16 else "")
                info.append(f"手动读音覆盖 {len(ids)} 段（第 {nums} 段）")
            elif any(
                q.strip() and not q.lstrip().startswith("#") for q in text.splitlines()
            ):
                info.append("手动读音未匹配正文")
            if inferred:
                info.append("自动提示　" + "　".join(sorted(inferred))[:85])
            self.hint.setToolTip("、".join(map(str, ids)))
            previous = options(self.project).get("pins", {})
            if any(k in previous and previous[k] != v for k, v in self.pins.items()):
                info.insert(0, "指定段的角色或台词已改变，请核对后重新保存。")
            self.hint.setText("　".join(info) if info else "当前正文没有匹配项。")
            return True
        except ValueError as exc:
            self.hint.setToolTip("")
            self.hint.setText(str(exc))
            return False

    def save_options(self):
        if self.entry.text().strip() and not self.add_rule():
            return
        if self.update_hint():
            opts = {
                "glossary": self.editor.toPlainText().strip(),
                "infer": self.infer.isChecked(),
            }
            if self.pins:
                opts["pins"] = dict(self.pins)
            self.project["speech_options"] = opts
            self.finish("glossary")
