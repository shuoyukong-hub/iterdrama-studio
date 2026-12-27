"""IterDrama desktop entry point and interactive project workspace."""

import os
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__" and "--job" in sys.argv:
    from services import worker

    worker(sys.argv[sys.argv.index("--job") + 1])
    raise SystemExit

import bisect
import copy
import difflib
import re
import shutil
import uuid
from PySide6.QtCore import Qt, QUrl, QTimer, QProcess, QStandardPaths, QLockFile, QSize
from PySide6.QtGui import QIcon, QColor, QFont
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QLineEdit,
    QPlainTextEdit,
    QSlider,
    QFileDialog,
    QMessageBox,
    QTextBrowser,
    QScrollArea,
    QGridLayout,
    QFrame,
    QInputDialog,
    QDialog,
    QComboBox,
    QMenu,
    QAbstractItemView,
)
from studio_data import (
    ASSETS,
    read,
    save,
    digest,
    new_project,
    imported,
    display,
    person,
    segment,
    assign,
    validate,
    size,
    bounds,
    clear_media,
    Library,
    media_file,
    DEFAULTS,
    desktop_settings,
    review_route,
    VOICES,
    DIMS,
    grade_labels,
    verdict as grade_verdict,
    EMOTIONS,
    snapshot,
    current_score,
)
from audio_drama.review_state import (current_review, decision_score, pin_legacy_review,
                                      review_key, text_ready)
from local_speech import ENGINES, VoiceBank, local, review_enabled
from studio_flow import describe_gaps, next_step, speakers, voice_gaps
from local_ui import clone_settings, manage_bank
from forms import label, button, ask, character
from exports import lines, export, editorial_notes, requirement_label, repeat_review_note
import measurements


def layout(parent=None, vertical=False, space=8, padding=0):
    box = (QVBoxLayout if vertical else QHBoxLayout)(parent)
    box.setContentsMargins(padding, padding, padding, padding)
    box.setSpacing(space)
    return box


def pane(style="", vertical=True, padding=14):
    widget = QFrame()
    widget.setObjectName(style)
    return widget, layout(widget, vertical, padding=padding)


def clock(ms):
    seconds = int(ms / 1000)
    return f"{seconds // 60:02}:{seconds % 60:02}"


def clear(box):
    while box.count():
        item = box.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            clear(item.layout())


def error_box(kind, exc, tb):
    if os.getenv("ITERDRAMA_QA"):
        import traceback

        traceback.print_exception(kind, exc, tb)
        QApplication.exit(2)
    else:
        QMessageBox.warning(
            None, "IterDrama", str(exc)[:350] or "操作未完成，请检查作品内容。"
        )


from PySide6.QtGui import QPainter, QPen, QPixmap, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QSpinBox,
    QDoubleSpinBox,
    QSizePolicy,
    QLabel,
    QProgressBar,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)
from forms import combo
import html
from services import credential

PAGES = [
    "作品首页",
    "创作配置",
    "剧本编辑",
    "反馈评审",
    "版本对比",
    "角色画像",
    "配音工作室",
    "系统设置",
]


def row(box, *args):
    h = layout(space=10)
    for a in args:
        if a is None:
            h.addStretch()
        elif isinstance(a, tuple):
            h.addWidget(*a)
        else:
            h.addWidget(a)
    box.addLayout(h)
    return h


def spin(lo, hi, step=1):
    w = QSpinBox() if isinstance(step, int) else QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    if isinstance(w, QDoubleSpinBox) and step < 0.01:
        w.setDecimals(3)
    return w


def card(box, title="", stretch=0):
    w, b = pane("card", True, 19)
    b.setSpacing(13)
    box.addWidget(w, stretch)
    if title:
        b.addWidget(label(title, "h2"))
    return b


def pair(box):
    h = layout(space=18)
    box.addLayout(h, 1)
    return h


def pick(w, val):
    n = w.findData(val)
    if n == -1:
        w.addItem(str(val), val)
        n = w.count() - 1
    w.setCurrentIndex(n)


def review_batches(history):
    """Separate successive runs, including old projects without a run identifier."""
    batch = 0
    ids = []
    metric = None
    for version in history:
        if "overall_score" in version["evaluation"]:
            current = version["evaluation"].get("metric_profile")
            if not batch or re.search(r"第\s*1\s*轮", version["label"]) or current != metric:
                batch += 1
            metric = current
        ids.append(batch)
    return ids


def retained_path(points):
    """Each x has a candidate. Only accepted candidates move the retained line."""
    retained = None
    for _, value, accepted in points:
        if accepted:
            retained = value
        yield retained


class Chart(QWidget):
    def __init__(self, owner, kind):
        super().__init__()
        self.owner = owner
        self.kind = kind
        self.points = []
        self.hits = []
        self.setMinimumHeight({"trend": 135, "arc": 109, "track": 43}[kind])
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if not self.hits:
            return
        x = event.position().x()
        if self.kind == "track":
            idx = next((i for end, i in self.hits if end > x), self.hits[-1][1])
        else:
            idx = min(self.hits, key=lambda v: abs(v[0] - x))[1]
        w = self.owner
        if self.kind == "trend":
            w.version.setCurrentIndex(idx)
        else:
            w.rows.setCurrentRow(idx)
            if self.kind == "track" and w.p["audio"]:
                w.jump(idx)

    def paintEvent(self, event):
        w = self.owner
        self.hits = []
        if not w.p:
            return
        a = QPainter(self)
        a.setRenderHint(QPainter.Antialiasing)
        a.setPen(QColor("#738099"))
        W = self.width()
        H = self.height()
        current = w.rows.currentRow()
        rows = w.p["story"]["segments"]
        if self.kind == "track":
            media = w.p["audio"]
            starts = media.get("starts", []) + [media.get("duration", 0) * 1000]
            weights = (
                [max(1, b - a) for a, b in zip(starts, starts[1:])]
                if len(starts) == len(rows) + 1
                else [max(1, len(r["text"])) for r in rows]
            )
            x = 0
            total = sum(weights)
            for i, v in enumerate(weights):
                end = x + v / total * W
                self.hits.append((end, i))
                a.setPen(Qt.NoPen)
                a.setBrush(
                    QColor(
                        "#5849da"
                        if current == i
                        else "#dfe5f2"
                        if rows[i]["speaker"] == "narrator"
                        else "#cbc6ff"
                    )
                )
                a.drawRoundedRect(round(x), 2, max(1, round(end - x) - 3), H - 4, 5, 5)
                if end - x > 28:
                    a.setPen(QColor("white" if current == i else "#324366"))
                    a.drawText(
                        int(x),
                        0,
                        int(end - x) - 2,
                        H,
                        Qt.AlignCenter,
                        str(i + 1).zfill(2),
                    )
                x = end
            a.end()
            return
        trend = self.kind == "trend"
        pts = (
            [
                (i, decision_score(r["evaluation"]), r["accepted"])
                for i, r in enumerate(w.p["history"])
                if decision_score(r["evaluation"]) is not None
                and w.batch_ids[i] == w.selected_batch
            ]
            if trend
            else self.points
        )
        if not pts:
            a.drawText(
                self.rect(),
                Qt.AlignCenter,
                "完成评审后显示评分变化"
                if trend
                else "点击「规划演绎」预测全剧情绪曲线",
            )
            a.end()
            return
        target = (w.p["history"][pts[0][0]]["evaluation"].get("pass_threshold", w.p["threshold"])
                  if trend else w.p["threshold"])
        lo = max(0, min([target] + [x[1] for x in pts]) - 0.28) if trend else 0
        hi = min(5, max([target] + [x[1] for x in pts]) + 0.28) if trend else 1

        def y(val):
            return round(25 + (hi - val) / (hi - lo) * (H - 56))

        for k in range(3):
            yy = y(lo + (hi - lo) * k / 2)
            a.setPen(QColor("#e6e9f0"))
            a.drawLine(10, yy, W - 10, yy)
        if trend:
            a.setPen(QPen(QColor("#d18a35"), 1, Qt.DashLine))
            a.drawLine(5, y(target), W - 94, y(target))
            a.setPen(QColor("#a55e13"))
            a.drawText(W - 90, y(target) + 5, f"目标 {target:.2f}")
        xy = []
        for n, pt in enumerate(pts):
            if trend:
                idx, v, ok = pt
                x = round(30 + (W - 145) * n / max(1, len(pts) - 1))
                self.hits.append((x, idx))
            else:
                x = round(12 + pt["position_pct"] * (W - 24))
                v = pt["intensity"]
                ok = True
            xy.append((x, y(v), v, ok))
        # Plot the manuscript actually retained at the end of each scored round.
        # Declined or pending candidates remain separately selectable.
        line = xy
        if trend:
            line = []
            for (x, yy, _, accepted), kept in zip(xy, retained_path(pts)):
                if kept is None:
                    continue
                base_y = y(kept)
                line.append((x, base_y))
                if not accepted:
                    a.setPen(QPen(QColor("#d08488"), 1, Qt.DashLine))
                    a.drawLine(x, base_y, x, yy)
        a.setPen(QPen(QColor("#6153df"), 3))
        for left, right in zip(line, line[1:]):
            a.drawLine(*left[:2], *right[:2])
        for n, (x, yy, val, ok) in enumerate(xy):
            col = QColor("#5849da" if ok else "#c34c50")
            if trend and pts[n][0] == w.version.currentIndex():
                a.setBrush(Qt.NoBrush)
                a.setPen(QPen(col, 1))
                a.drawEllipse(x - 7, yy - 7, 14, 14)
            a.setPen(Qt.NoPen)
            a.setBrush(col)
            a.drawEllipse(x - 4, yy - 4, 8, 8)
            if trend and (
                n % max(1, round(len(pts) * 70 / max(W - 145, 1))) == 0
                or n == len(pts) - 1
            ):
                a.setPen(col)
                a.drawText(x - 27, yy - 23, 54, 19, Qt.AlignCenter, f"{val:.3f}")
                a.drawText(
                    x - 29,
                    H - 23,
                    58,
                    20,
                    Qt.AlignCenter,
                    grade_verdict(False, w.p["history"][pts[n][0]]["evaluation"]) if not ok else f"第 {n + 1} 轮",
                )
        if not trend and rows:
            self.hits = [
                (12 + (W - 24) * i / max(len(rows) - 1, 1), i) for i in range(len(rows))
            ]
            x = int(self.hits[max(0, min(current, len(rows) - 1))][0])
            a.setPen(QPen(QColor("#8479ed"), 2))
            a.drawLine(x, 6, x, H - 21)
            a.drawText(10, H - 4, "开场")
            a.drawText(W - 43, H - 4, "结尾")
        a.end()


class Requirements(QTableWidget):
    def __init__(self):
        super().__init__(0, 1)
        self.horizontalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setDefaultSectionSize(49)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setStyleSheet(
            "QTableWidget{background:white;alternate-background-color:#f6f7fb;border:1px solid #e3e7f0;border-radius:8px;selection-background-color:#eeedff;selection-color:#4937bd}QHeaderView::section{color:#5849da;background:#f4f3ff;border:0;padding:6px}"
        )
        self.cellChanged.connect(lambda *_: self.adjust_rows())

    def adjust_rows(self):
        self.resizeRowsToContents()
        for i in range(self.rowCount()):
            self.setRowHeight(i, max(49, self.rowHeight(i) + 10))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.adjust_rows()

    def setPlainText(self, value):
        self.setRowCount(0)
        for line in value.splitlines():
            if line.strip():
                self.appendPlainText(line)

    def appendPlainText(self, line):
        i = self.rowCount()
        self.insertRow(i)
        self.setVerticalHeaderItem(i, QTableWidgetItem(f"H{i + 1}"))
        self.setItem(i, 0, QTableWidgetItem(line))

    def toPlainText(self):
        return "\n".join(
            self.item(i, 0).text() for i in range(self.rowCount()) if self.item(i, 0)
        )


class Window(QMainWindow):
    def __init__(self, base):
        super().__init__()
        from audio_drama import __version__
        self.setWindowTitle(f"IterDrama {__version__}  ·  有声剧创作工作台")
        self.setWindowIcon(QIcon(str(ASSETS / "studio.ico")))
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(
            min(1480, available.width() - 24), min(948, available.height() - 54)
        )
        self.setMinimumSize(960, 600)
        self.lib = Library(base)
        self.lib.demos()
        self.bank = VoiceBank(base)
        self.configfile = base / "settings.json"
        self.cfg = desktop_settings(read(self.configfile) if self.configfile.exists() else {})
        self.p = None
        self.key = ""
        self.proc = None
        self.loading = False
        self.archived = False
        self.dirty = False
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self.player.mediaStatusChanged.connect(self.media_status)
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(self.update_button)
        self.player.errorOccurred.connect(
            lambda *_: self.notice("播放失败，请检查音频文件")
        )
        self.previewing = False
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self.commit)
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll)
        self.filter = 0
        self.offset = 0
        self.active_role = ""
        self.loading = True
        root = QWidget()
        self.setCentralWidget(root)
        frame = layout(root, space=0)
        self.sidebar, nav = pane("sidebar", True, 15)
        frame.addWidget(self.sidebar)
        self.sidebar.setFixedWidth(193)
        nav.setSpacing(10)
        brand = button("  IterDrama", self.home, "brand")
        brand.setIcon(self.windowIcon())
        brand.setIconSize(QSize(28, 28))
        nav.addWidget(brand)
        nav.addSpacing(18)
        nav.addWidget(button("＋   新建作品", self.create, "accent"))
        self.nav = []
        for i, s in enumerate(PAGES):
            if i in (1, 5):
                nav.addSpacing(14)
                nav.addWidget(
                    label("    " + ("创作" if i == 1 else "声音制作"), "muted")
                )
            if i == 7:
                nav.addStretch()
            b = button("    " + s, lambda k=i: self.go(k), "nav")
            b.setCheckable(True)
            b.setIcon(QIcon(str(ASSETS / f"nav{i}.png")))
            b.setIconSize(QSize(19, 19))
            nav.addWidget(b)
            self.nav.append(b)
        body = layout(vertical=True, space=0)
        frame.addLayout(body, 1)
        self.top, h = pane("header", False, 13)
        body.addWidget(self.top)
        h.addWidget(button("我的作品", self.home, "plain"))
        self.title = label("", "headerTitle")
        self.title.setMaximumHeight(38)
        h.addWidget(self.title, 1)
        self.note = label("本地作品库", "muted")
        h.addWidget(self.note)
        self.export_btn = button("导出作品", self.export_file)
        h.addWidget(self.export_btn)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        self.sub = []
        self.pages = []
        for i, fn in enumerate(
            [
                self.library_ui,
                self.brief_ui,
                self.editor_ui,
                self.review_ui,
                self.compare_ui,
                self.profile_ui,
                self.sound_ui,
                self.settings_ui,
            ]
        ):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setObjectName("page")
            w, v = pane("library", True, 25)
            v.setSpacing(16)
            area.setWidget(w)
            self.stack.addWidget(area)
            self.pages.append(w)
            h = layout()
            v.addLayout(h)
            cap = layout(vertical=True)
            h.addLayout(cap, 1)
            cap.addWidget(label(PAGES[i] if i else "我的作品", "h1"))
            sub = label("", "muted")
            cap.addWidget(sub)
            self.sub.append(sub)
            fn(v, h)
        bar, f = pane("activity", False, 6)
        body.addWidget(bar)
        self.message = label("", "muted")
        self.message.setMaximumHeight(41)
        f.addWidget(self.message, 1)
        self.next_btn = button("", self.jump_next, "small")
        f.addWidget(self.next_btn)
        self.next_btn.hide()
        self.stop_button = button("停止任务", self.cancel, "small")
        f.addWidget(self.stop_button)
        self.stop_button.hide()
        self.loading = False
        self.home()

    def notice(self, text):
        self.message.setText(str(text or "就绪"))
        self.message.setToolTip(self.message.text())

    def refresh_step(self):
        if self.loading or self.proc:
            self.next_btn.hide()
            return
        page = self.stack.currentIndex()
        step = next_step(self.p, self.cfg, self.bank, getattr(self, "folder", None), page)
        if not step or step[0] == page:
            self.next_btn.hide()
            return
        self.next_btn.setText("下一步 · " + step[1])
        self.next_btn.setToolTip(step[2])
        self.next_btn.show()

    def jump_next(self):
        if self.proc or not self.p:
            return
        step = next_step(self.p, self.cfg, self.bank, self.folder, self.stack.currentIndex())
        if step:
            self.go(step[0])
            if step[0] == 5:
                self.focus_voice_gap(voice_gaps(self.p, self.cfg, self.bank))
            self.notice(step[2])

    def focus_voice_gap(self, gaps):
        name = next(iter(gaps), None)
        for i in range(self.roles.count()):
            if self.roles.item(i).data(Qt.UserRole) == name:
                self.roles.setCurrentRow(i)
                break

    def go(self, i):
        if self.proc:
            return
        if self.act_dirty:
            try:
                self.save_act()
            except ValueError:
                if not ask(
                    self,
                    "未保存的演绎",
                    "正文不完整，无法应用演绎。放弃本句参数并切换页面？",
                ):
                    return
                self.act_dirty = False
        if i not in (0, 7) and not self.p:
            if i == 1:
                return self.create()
            self.notice("请先打开作品或新建有声剧。")
            i = 0
        self.commit()
        if i != 6 and self.player.isPlaying():
            self.player.pause()
        if i == 0 and self.p:
            self.unload()
            self.p = None
            self.key = ""
        self.stack.setCurrentIndex(i)
        for n, b in enumerate(self.nav):
            b.setChecked(n == i)
        self.export_btn.setVisible(i not in (0, 7))
        self.title.setText("/    " + self.p["title"] if i not in (0, 7) else "")
        self.note.setText("本地作品库" if i in (0, 7) else "已保存")
        if i == 0:
            self.cards()
        if i in (1, 3):
            self.show_model_routes()
        if i == 3:
            self.review()
        if i == 4:
            self.diff()
        if i == 5:
            self.profile()
        if i == 6:
            self.audio_sync()
        if i == 7:
            self.notice("密钥按接口地址保存。连接测试会向对应服务发送测试请求。")
        elif i != 0:
            self.notice(self.p.get("stop") if i in (2, 3, 4) and self.p.get("stop") else self.p["status"])
        self.refresh_step()

    def home(self):
        self.go(0)
        self.notice("作品库  ·  " + str(self.lib.root))

    def open_tutorial(self):
        self.open(self.lib.tutorial())
        self.notice("离线练习稿。试试拆分台词、保存版本，再到版本对比查看差异。")

    def library_ui(self, v, h):
        h.addWidget(button("打开练习稿", self.open_tutorial, "plain"))
        h.addWidget(button("导入剧本", self.import_file))
        h.addWidget(button("＋   新建有声剧", self.create, "accent"))
        tabs = layout()
        v.addLayout(tabs)
        self.tabs = []
        for i, name in enumerate(["全部作品", "最近编辑", "已归档"]):
            b = button(name, lambda k=i: self.tab(k), "tab")
            b.setCheckable(True)
            tabs.addWidget(b)
            self.tabs.append(b)
        tabs.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索作品名或角色")
        self.search.setMinimumWidth(268)
        self.search.textChanged.connect(lambda: self.tab(self.filter))
        tabs.addWidget(self.search)
        self.grid = QGridLayout()
        self.grid.setSpacing(16)
        v.addLayout(self.grid, 1)
        self.page_info = label("", "muted")
        self.page_info.setWordWrap(False)
        self.prev = button("上一页", lambda: self.turn(-1), "plain")
        self.next = button("下一页", lambda: self.turn(1), "plain")
        row(v, self.page_info, None, self.prev, self.next)

    def tab(self, i):
        self.offset = 0
        self.filter = i
        self.archived = i == 2
        self.cards()

    def turn(self, d):
        self.offset += d * 6
        self.cards()

    def cards(self):
        clear(self.grid)
        for i, b in enumerate(self.tabs):
            b.setChecked(i == self.filter)
        allitems = self.lib.items(self.archived)
        q = self.search.text().strip().lower()
        entries = [
            x
            for x in allitems
            if q
            in (
                " ".join(
                    [x[2]["title"]] + [c["name"] for c in x[2]["story"]["characters"]]
                )
            ).lower()
        ]
        if self.filter == 1:
            entries = entries[:6]
        self.sub[0].setText(
            f"{len(allitems)} 部作品    ·    {sum(bool(x[2]['audio']) for x in allitems)} 部已合成整剧"
        )
        self.offset = max(0, min(self.offset, 6 * ((len(entries) - 1) // 6)))
        self.page_info.setText(
            f"共 {len(entries)} 部作品    /    第 {self.offset // 6 + 1} 页"
        )
        self.prev.setEnabled(self.offset > 0)
        self.next.setEnabled(self.offset + 6 < len(entries))
        for n, (key, stamp, p) in enumerate(entries[self.offset : self.offset + 6]):
            w, c = pane("card", True, 13)
            c.setSpacing(5)
            idx = next(
                (
                    i
                    for i, x in enumerate(
                        ["冰场", "座位", "雨伞", "底片", "织样", "末版"]
                    )
                    if x in p["title"]
                ),
                int(digest(key)[:4], 16) % 6,
            )
            pic = QLabel()
            pic.setPixmap(QPixmap(str(ASSETS / f"cover{idx}.png")))
            pic.setScaledContents(True)
            pic.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
            pic.setMinimumHeight(74)
            pic.setMaximumHeight(142)
            pic.setCursor(Qt.PointingHandCursor)
            pic.mouseReleaseEvent = lambda e, k=key: self.open(k)
            c.addWidget(pic, 1)
            name = label(p["title"], "h2")
            name.setToolTip(p["title"])
            name.setMaximumHeight(54)
            row(c, (name, 1), button("•••", lambda k=key: self.menu(k), "plain"))
            score = current_score(p)
            fields = [
                str(size(p["story"])) + " 字符",
                str(len(p["story"]["characters"])) + " 个角色",
            ]
            if score != None:
                fields.append(f"{score:.3f} 分")
            if p["audio"]:
                fields.append(clock(p["audio"]["duration"] * 1000))
            meta = label("   ·   ".join(fields), "muted")
            meta.setToolTip("最近编辑 " + stamp)
            c.addWidget(meta)
            row(
                c,
                (label("已合成" if p["audio"] else p["status"], "badge"), 1),
                button("打开作品  →", lambda k=key: self.open(k), "plain"),
            )
            self.grid.addWidget(w, n // 3, n % 3)
        for i in range(3):
            self.grid.setColumnStretch(i, 1)
        for i in range(2):
            self.grid.setRowStretch(i, 1)
        if not entries:
            self.grid.addWidget(label("没有匹配的作品。", "muted"), 0, 0)

    def create(self):
        if self.act_dirty:
            self.save_act()
        self.commit()
        p = new_project("未命名作品")
        self.open(self.lib.store(p))

    def route_label(self, role):
        from audio_drama.model_router import local_endpoint
        if role == "evaluator":
            route = review_route(self.cfg)
            if route == "codex":
                return "Codex 账号"
            if route != "api":
                return "请检查设置"
        try:
            return "本机接口" if local_endpoint(self.cfg.get(role + "_url", "")) else "在线 API"
        except (TypeError, ValueError):
            return "请检查地址"

    def show_model_routes(self):
        writer, review = self.route_label("writer"), self.route_label("evaluator")
        self.sub[1].setText(f"写作与导演 · {writer}　　 评审与核验 · {review}")
        self.sub[1].setToolTip("系统设置中可分别配置两条通道。关闭自动评审后，生成初稿仅调用写作模型。")

    def brief_ui(self, v, h):
        self.show_model_routes()
        h.addWidget(button("保存草稿", lambda: self.commit(True)))
        self.generate = button("生成初稿并评审", self.generate_now, "accent")
        h.addWidget(self.generate)
        cols = pair(v)
        b = card(cols, "故事设定", 6)
        c = card(cols, "角色设定", 4)
        self.fields = {
            "title": QLineEdit(),
            "genre": combo(
                {
                    s: s
                    for s in [
                        "自定义",
                        "体育 · 剧情",
                        "悬疑",
                        "情感",
                        "校园",
                        "科幻",
                        "日常",
                    ]
                }
            ),
            "premise": QPlainTextEdit(),
            "cast": QPlainTextEdit(),
            "requirements": Requirements(),
            "target": spin(50, 10000),
            "threshold": spin(0, 5, 0.05),
            "limit": spin(1, 10),
            "auto_review": QCheckBox("生成后自动评审"),
            "active_revision": QCheckBox("主动改稿"),
        }
        f = self.fields
        f["genre"].setEditable(True)
        row(
            b,
            label("作品名称", "muted"),
            (f["title"], 2),
            label("题材", "muted"),
            (f["genre"], 1),
        )
        f["premise"].setPlaceholderText("谁在什么地方遇到了怎样的难题？")
        b.addWidget(label("故事梗概", "h3"))
        b.addWidget(f["premise"], 2)
        row(
            b,
            label("验收要求", "h3"),
            label("双击编辑", "muted"),
            None,
            button("移除所选", self.remove_req, "danger"),
            button("＋  添加要求", self.add_req, "plain"),
        )
        b.addWidget(f["requirements"], 3)
        f["cast"].setPlaceholderText("每行填写一位角色的姓名、身份和性格。")
        c.addWidget(f["cast"], 1)
        row(
            c,
            button("＋  添加角色", self.add_cast, "plain"),
            None,
            button("角色画像  →", lambda: self.go(5), "plain"),
        )
        c.addWidget(label("生成与反馈", "h2"))
        self.range_label = label("", "muted")
        for k, s in [
            ("target", "目标字符数"),
            ("limit", "最多轮次"),
            ("threshold", "达标总分"),
        ]:
            row(c, (label(s), 1), (f[k], 1))
        c.addWidget(self.range_label)
        f["active_revision"].setToolTip(
            "在最多轮次内，达标后仍可继续改稿。每次尝试先请评审模型通读全稿，证据不足时保留原稿。"
            "关闭后采用定向修订。单次评审不改稿。"
        )
        row(c, f["auto_review"], f["active_revision"], None)
        c.addWidget(label("已有正文时，重新生成会另建作品。", "muted"))
        for k, w in f.items():
            sig = (
                w.cellChanged
                if k == "requirements"
                else w.currentTextChanged
                if k == "genre"
                else w.toggled
                if k in ("auto_review", "active_revision")
                else w.valueChanged
                if k in ("limit", "threshold", "target")
                else w.textChanged
            )
            sig.connect(self.brief_edit)

    def remove_req(self):
        grid = self.fields["requirements"]
        if grid.currentRow() >= 0 and ask(self, "移除要求", "删除选中的验收要求？"):
            grid.removeRow(grid.currentRow())
            grid.setVerticalHeaderLabels([f"H{i + 1}" for i in range(grid.rowCount())])
            self.brief_edit()

    def add_req(self):
        s, ok = QInputDialog.getText(self, "添加要求", "验收条件")
        if ok and s.strip():
            self.fields["requirements"].appendPlainText(s.strip())

    def add_cast(self):
        s, ok = QInputDialog.getText(self, "添加角色", "姓名、身份和性格")
        if ok and s.strip():
            self.fields["cast"].appendPlainText(s.strip())

    def brief_edit(self, *args):
        if self.loading or not self.p:
            return
        p = self.p
        old_key = review_key(p)
        pin_legacy_review(p)
        if self.fields["target"].value() != p["target"]:
            p.pop("low", None)
            p.pop("high", None)
        for k, w in self.fields.items():
            p[k] = (
                w.isChecked()
                if k in ("auto_review", "active_revision")
                else w.value()
                if k in ("limit", "threshold", "target")
                else w.currentText()
                if k == "genre"
                else w.text().strip() or "未命名作品"
                if k == "title"
                else w.toPlainText()
            )
        self.title.setText("/    " + p["title"])
        if self.sender() is self.fields["title"]:
            p["story"]["title"] = p["title"]
        if not p["story"]["segments"]:
            p["story"]["title"] = p["title"]
        elif review_key(p) != old_key:
            if current_score(p) is None:
                p.update(status="设定已变更 · 请重新评审", stop="")
            else:
                p.update(status="已达标" if text_ready(p) else "待审稿", stop="")
        self.generate.setText(
            ("另建初稿" if self.rows.count() else "生成初稿")
            + ("并评审" if p.get("auto_review", True) else "")
        )
        self.dirty = True
        self.note.setText("编辑中")
        self.save_timer.start(450)
        self.summary()

    def generate_now(self):
        if not self.p["premise"].strip():
            return self.notice("请填写故事梗概。")
        if self.rows.count():
            if not ask(self, "另建作品", "将保留现有作品并另建一份初稿，继续吗？"):
                return
            self.commit()
            p = new_project(self.p["title"])
            p.update({k: self.p.get(k, True) for k in self.fields})
            p.update({k: self.p[k] for k in ("low", "high") if k in self.p})
            self.open(self.lib.store(p))
        self.start("generate")

    def editor_ui(self, v, h):
        self.count = self.sub[2]
        h.addWidget(button("保存版本", self.bookmark))
        h.addWidget(button("进入反馈评审", lambda: self.go(3), "accent"))
        cols = pair(v)
        c = card(cols, "", 7)
        b = card(cols, "", 4)
        self.text = QPlainTextEdit()
        self.speaker = QComboBox()
        row(
            c,
            label("剧本正文", "h2"),
            None,
            button("撤销", self.text.undo, "plain"),
            button("重做", self.text.redo, "plain"),
            button("＋ 插入片段", lambda: self.operate("add"), "plain"),
        )
        self.rows = QListWidget()
        self.rows.setObjectName("rows")
        self.rows.setWordWrap(True)
        self.rows.setTextElideMode(Qt.ElideNone)
        self.rows.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rows.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.rows.currentRowChanged.connect(self.show_line)
        self.rows.itemDoubleClicked.connect(lambda it: self.jump(self.rows.row(it)))
        c.addWidget(self.rows, 1)
        self.line_no = label("", "muted")
        row(
            c,
            (self.line_no, 1),
            button("上一段", lambda: self.move_row(-1), "plain"),
            button("下一段", lambda: self.move_row(1), "plain"),
        )
        b.addWidget(label("编辑片段", "h2"))
        b.addWidget(label("发言人", "muted"))
        b.addWidget(self.speaker)
        self.speaker.currentIndexChanged.connect(self.edit_line)
        b.addWidget(label("台词或旁白", "muted"))
        self.text.textChanged.connect(self.edit_line)
        b.addWidget(self.text, 1)
        row(
            b,
            *[
                button(name, lambda a=op: self.operate(a), "small")
                for name, op in zip(
                    ["拆分", "合并", "上移", "下移"], ["split", "merge", "up", "down"]
                )
            ],
        )
        row(
            b,
            button("删除本段", lambda: self.operate("delete"), "danger"),
            None,
            button("添加角色", lambda: self.role(None), "plain"),
        )
        self.hint = label("", "hint")
        self.hint.setMaximumHeight(126)
        b.addWidget(self.hint)

    def move_row(self, d):
        i = self.rows.currentRow() + d
        if 0 <= i < self.rows.count():
            self.rows.setCurrentRow(i)

    def review_ui(self, v, h):
        self.grade = self.sub[3]
        h.addWidget(button("可配音性", self.show_metrics))
        h.addWidget(button("重新评审", lambda: self.start("check")))
        h.addWidget(button("继续自动优化", lambda: self.start("optimize"), "accent"))
        cols = pair(v)
        b = card(cols, "", 1)
        c = card(cols, "", 1)
        self.score = label("", "score")
        self.delta = label("", "badge")
        self.delta.setWordWrap(False)
        self.trend = Chart(self, "trend")
        row(b, label("判定分变化", "h2"), None, self.delta)
        self.score_detail = label("", "muted")
        self.score_detail.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row(b, self.score, (self.score_detail, 1))
        b.addWidget(self.trend, 1)
        self.grade_title = label("八维评分", "h2")
        self.grade_note = label("各项 ≥ 3　纯听 ≥ 4", "muted")
        row(c, self.grade_title, None, self.grade_note)
        self.bars = {}
        for k, name in grade_labels({}).items():
            bar = QProgressBar()
            bar.setRange(0, 50)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            n = label(name)
            n.setFixedWidth(118)
            score = label("—", "h3")
            score.setFixedWidth(35)
            row(c, n, (bar, 1), score)
            self.bars[k] = (n, bar, score)
        cols = pair(v)
        b = card(cols, "问题与证据", 6)
        c = card(cols, "", 4)
        self.info = QTextBrowser()
        self.info.setOpenLinks(False)
        self.info.anchorClicked.connect(self.locate)
        self.info.setMinimumHeight(165)
        b.addWidget(self.info, 1)
        row(
            c,
            label("迭代记录", "h2"),
            None,
            button("版本对比  →", self.compare_selected, "plain"),
        )
        self.version = QComboBox()
        self.version.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.version.currentIndexChanged.connect(self.review)
        c.addWidget(self.version)
        self.decisions = QTextBrowser()
        self.decisions.setOpenLinks(False)
        self.decisions.anchorClicked.connect(
            lambda u: self.version.setCurrentIndex(int(u.path()))
        )
        c.addWidget(self.decisions, 1)

    def show_metrics(self):
        project = self.p
        dialog = QDialog(self)
        dialog.setWindowTitle("可配音性 · 客观指标")
        if self.testAttribute(Qt.WA_DontShowOnScreen):
            dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.resize(740, 540)
        box = QVBoxLayout(dialog)
        versions = QComboBox()
        versions.addItem("当前编辑稿")
        for i in range(self.version.count()):
            versions.addItem(self.version.itemText(i))
        selected = self.version.currentIndex()
        if selected >= 0 and project["history"][selected]["story"] != project["story"]:
            versions.setCurrentIndex(selected + 1)
        view = QTextBrowser()
        view.setOpenLinks(False)

        def display_metrics():
            idx = versions.currentIndex() - 1
            story = project["story"] if idx < 0 else project["history"][idx]["story"]
            view.setHtml(
                measurements.details(
                    story,
                    project["plan"] if idx < 0 else None,
                    project["voices"],
                    links=True,
                )
            )

        def jump(url):
            dialog.accept()
            idx = versions.currentIndex() - 1
            if idx >= 0:
                self.version.setCurrentIndex(idx)
                self.locate(url)
            else:
                self.go(2)
                for i, item in enumerate(project["story"]["segments"]):
                    if item.get("segment_id") == url.path():
                        self.rows.setCurrentRow(i)
                        break

        versions.currentIndexChanged.connect(display_metrics)
        view.anchorClicked.connect(jump)
        box.addWidget(versions)
        box.addWidget(view)
        display_metrics()
        dialog.exec()

    def compare_selected(self):
        k = self.version.currentIndex()
        history = self.p["history"]
        previous = next((i for i in range(k - 1, -1, -1) if history[i]["accepted"]), 0)
        self.before.setCurrentIndex(previous)
        self.after.setCurrentIndex(k)
        self.go(4)

    def review(self):
        if self.loading or not self.p:
            return
        hist = self.p["history"]
        i = self.version.currentIndex()
        v = hist[i] if i >= 0 else {}
        e = v.get("evaluation", {})
        val = decision_score(e)
        self.score.setText(f"{val:.3f} / 5" if val is not None else "暂无评分")
        raw = e.get("overall_score")
        self.score.setToolTip(f"单稿原分 {raw:.3f}　判定分 {val:.3f}" if val is not None and isinstance(raw, (float, int)) else "")
        info = []
        if val is not None and isinstance(raw, (int, float)) and raw != val:
            info.append(f"单稿原分 {raw:.3f}")
        self.selected_batch = (
            self.batch_ids[i]
            if i >= 0 and self.batch_ids[i]
            else max(self.batch_ids, default=0)
        )
        first = next(
            (
                decision_score(x["evaluation"])
                for j, x in enumerate(hist)
                if decision_score(x["evaluation"]) is not None
                and x["evaluation"].get("metric_profile") == e.get("metric_profile")
                and self.batch_ids[j] == self.selected_batch
            ),
            None,
        )
        prefix = (
            grade_verdict(False, e) + "稿"
            if v and not v["accepted"]
            else "历史稿"
            if v and (self.p["story"] != v["story"] or (e and v is not current_review(self.p)))
            else "当前稿"
        )
        audit = e.get("fact_audit", {})
        pending = audit.get("pending_hard_requirements", [])
        closure_pending = (audit.get("closure_check") or {}).get("classification_conflicts", [])
        if (
            val is not None
            and "pending_hard_requirements" not in audit
            and prefix == "当前稿"
            and self.p["requirements"].strip()
        ):
            from audio_drama.evaluator import pending_requirements

            pending = pending_requirements(
                re.split(r"[。！？；\n]", self.p["requirements"]),
                audit.get("requirements", []),
            )
        self.delta.setText(
            (
                f"{prefix}    {val - first:+.3f}   ·   "
                + (
                    "终局判定待核"
                    if closure_pending
                    else "硬要求待核"
                    if pending
                    else "旧版记录" if prefix == "历史稿"
                    else "可进入录音准备" if prefix == "当前稿" and text_ready(self.p)
                    else "尚未达标" if e.get("assessment")
                    else "已达总分线"
                    if val >= e.get("pass_threshold", self.p["threshold"])
                    else "未达总分线"
                )
            )
            if val is not None
            else prefix
        )
        if any(not r["accepted"] and self.batch_ids[j] == self.selected_batch
               and decision_score(r["evaluation"]) is not None for j, r in enumerate(hist)):
            info.append("实线为保留稿，红点为未采纳稿")
        self.score_detail.setText("\n".join(info))
        self.trend.setToolTip("实线表示每轮结束时的保留分，红点表示未采纳的候选分。点击圆点可查看该版本。")
        self.trend.update()
        comments = []
        labels = grade_labels(e)
        shared = len(labels) == 8
        self.grade_title.setText("八维判定分" if shared else "历史评分")
        self.grade_note.setText("各项 ≥ 3　纯听 ≥ 4" if shared else "旧量表 · 各项 ≥ 4")
        for index, (name, bar, num) in enumerate(self.bars.values()):
            for widget in (name, bar, num):
                widget.setVisible(index < len(labels))
            if index >= len(labels):
                continue
            k = list(labels)[index]
            name.setText(labels[k])
            d = e.get("dimensions", {}).get(k, {})
            raw_score = d.get("score") if isinstance(d, dict) else d
            score = e.get("assessment", {}).get("decision_scores", {}).get(k, raw_score)
            comment = d.get("comment", "") if isinstance(d, dict) else ""
            bar.setValue(round((score or 0) * 10))
            bar.setStyleSheet(
                "QProgressBar::chunk{background:"
                + ("#e29c43" if (score or 0) < (3 if shared and k != "audibility" else 4) else "#5849da")
                + ";border-radius:4px;}"
            )
            if score != raw_score and raw_score is not None:
                comment = f"原分 {raw_score:g}，判定分 {score:g}。{comment}"
            name.setToolTip(comment)
            bar.setToolTip(comment)
            num.setText("—" if score is None else f"{score:.1f}")
            if comment:
                comments.append(
                    "<p><b>" + labels[k] + "</b>　" + html.escape(comment) + "</p>"
                )
        esc = lambda v: html.escape(str(v))
        parts = [repeat_review_note(hist, v)]
        if pending:
            parts.append(
                '<p style="color:#a45615"><b>以下硬要求未通过或证据不足</b></p>'
            )
            parts.extend("<p>• " + esc(c) + "</p>" for c in pending)
        if not e:
            parts.append("此版本暂无评审。请先完成正文，再点击“重新评审”。")
        elif not e.get("issues"):
            parts.append("本轮未登记问题。")
        for x in e.get("issues", []):
            from audio_drama.evaluator import contradicts_count

            measured = size(v["story"])
            lo, hi = bounds(self.p)
            if lo <= measured <= hi and contradicts_count(x, lo, hi):
                parts.append(
                    f"<p><b>计数复核</b>　正文实测 {measured} 字符，符合 {lo}–{hi} 范围。已标记原评审的篇幅误判，不建议据此删稿。</p>"
                )
                continue
            severity = {
                "minor": "轻微",
                "major": "重要",
                "critical": "严重",
                "severe": "严重",
            }.get(x.get("severity"), x.get("severity", "待核"))
            parts.append(
                "<p><b>"
                + esc(severity)
                + "　"
                + esc(DIMS.get(x.get("dimension"), "正文"))
                + "</b></p><p>"
                + esc(x.get("evidence", ""))
                + "</p>"
            )
            for ref in x.get("evidence_refs", []):
                parts.append(
                    '<p><a href="ref:'
                    + esc(ref["segment_id"])
                    + '">定位原文　'
                    + esc(ref["quote"])
                    + "</a></p>"
                )
            parts.append("<p><b>修改建议　</b>" + esc(x.get("action", "")) + "</p>")
        for x in e.get("fact_audit", {}).get("requirements", []):
            flag = requirement_label(e, x)
            parts.append(
                f"<p><b>{flag}　</b>"
                + esc(x["requirement"])
                + "<br>"
                + esc(x.get("reason", ""))
                + "</p>"
            )
            for sub in x.get("parts", []):
                label = {"satisfied":"满足","violated":"违反"}.get(sub.get("status"),"待核")
                parts.append("<p>　" + esc(sub.get("aspect","")) + " · " + label + "</p>")
        audit = e.get("fact_audit", {})
        for item in (audit.get("closure_check") or {}).get("classification_conflicts", []):
            parts.append("<p><b>终局判定待核　</b>" + esc(item.get("entity", ""))
                         + "　" + esc(item.get("reason", "")) + "</p>")
        plan = audit.get("edit_plan", {})
        parts.append(editorial_notes(e))
        if plan.get("tasks"):
            parts.append("<p><b>本轮改稿目标</b></p>")
            for task in plan["tasks"]:
                parts.append("<p>" + esc(task.get("action", "")) + "<br>验收　"
                             + esc(task.get("acceptance", "")) + "</p>")
        if plan.get("tasks") or plan.get("editor"):
            parts.append("<p>实际变动　" + esc("、".join(audit.get("changed_ids", [])) or "无") + "</p>")
        for row in e.get("revision_review", {}).get("targets", []):
            result = {"resolved":"已修好", "unresolved":"尚未修好"}.get(row.get("status"),"待核")
            parts.append("<p><b>" + result + "　</b>" + esc(row.get("reason", "")) + "</p>")
        verdict = audit.get("release_decision", {})
        if verdict:
            parts.append("<p><b>保留稿　" + ("已达标" if verdict.get("retained_eligible") else "待审")
                         + "</b>　" + esc(str(verdict.get("retained_score", ""))) + " 分</p>")
        self.info.setHtml("".join(parts + comments))
        rec = []
        for k in reversed(range(len(hist))):
            item = hist[k]
            score = decision_score(item["evaluation"])
            score = "" if score is None else f"{score:.3f}"
            decision = self.reason(item)
            rec.append(
                f'<p><a href="round:{k}">'
                + (f"批次 {self.batch_ids[k]} · " if score != "" else "")
                + esc(item["label"])
                + "　"
                + str(score)
                + "</a>　"
                + grade_verdict(item["accepted"], item["evaluation"])
                + "<br>"
                + esc(decision)
                + "</p>"
            )
        self.decisions.setHtml(
            "<b>"
            + esc(self.reason(v))
            + "</b><p>"
            + esc(self.p.get("stop", ""))
            + "</p>"
            + "".join(rec)
        )

    def reason(self, v):
        return (
            (v.get("decision") or "")
            .replace("initial accepted", "首轮基线")
            .replace("accept: ", "接受 · ")
            .replace("rollback: ", "回滚 · ")
            .replace("hold: ", "待核 · ")
            .replace("technical: ", "未完成 · ")
            .replace("rescue: ", "暂存 · ")
        )

    def compare_ui(self, v, h):
        self.sub[4].setText("选择两个版本，对照原文、修改内容与核验结果。")
        h.addWidget(button("导出对比", self.export_diff))
        h.addWidget(button("恢复右侧版本", self.restore, "accent"))
        b = card(v, "", 1)
        self.before = QComboBox()
        self.after = QComboBox()
        self.changes = QCheckBox("只看差异")
        self.changes.setChecked(True)
        for w in (self.before, self.after):
            w.currentIndexChanged.connect(self.diff)
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.changes.toggled.connect(self.diff)
        row(b, (self.before, 1), label(" → "), (self.after, 1), self.changes)
        self.compare = QTextBrowser()
        self.compare.setMinimumHeight(310)
        b.addWidget(self.compare, 1)
        self.diffnote = label("", "badge")
        row(b, (self.diffnote, 1), button("下一处  ↓", self.next_change, "plain"))

    def diff(self):
        if self.loading or not self.p:
            return
        self.compare.clear()
        self.diffnote.clear()
        self.anchors = []
        self.anchor = 0
        if min(self.before.currentIndex(), self.after.currentIndex()) < 0:
            self.compare.setPlainText("请先在剧本编辑页保存版本。")
            return
        a, b = [self.p["history"][w.currentIndex()] for w in (self.before, self.after)]
        x, y = lines(a["story"]), lines(b["story"])
        blocks = []
        ids = [[r.get("segment_id") for r in v["story"]["segments"]] for v in (a, b)]
        ops = difflib.SequenceMatcher(None, *ids, autojunk=False).get_opcodes()
        aligned = []
        for op, i, j, k, l in ops:
            if op == "equal":
                aligned.extend(
                    (
                        "equal" if x[i + t] == y[k + t] else "replace",
                        i + t,
                        i + t + 1,
                        k + t,
                        k + t + 1,
                    )
                    for t in range(j - i)
                )
            else:
                aligned.append((op, i, j, k, l))
        for op, i, j, k, l in aligned:
            if op == "equal" and self.changes.isChecked():
                continue
            tag = ""
            if op != "equal":
                name = "change" + str(len(self.anchors))
                self.anchors.append(name)
                tag = f'<a name="{name}"></a>'
            for n in range(max(j - i, l - k)):
                cells = []
                for values, start, stop, color in [
                    (x, i, j, "#ffefef"),
                    (y, k, l, "#e8f8f1"),
                ]:
                    text = html.escape(values[start + n]) if start + n < stop else "—"
                    fill = "#f7f8fb" if op == "equal" else color
                    cells.append(
                        f'<td width="50%" bgcolor="{fill}">' + tag + text + "</td>"
                    )
                    tag = ""
                blocks.append("<tr>" + "".join(cells) + "</tr>")
        self.diffhtml = (
            '<table width="100%" cellspacing="9" cellpadding="13"><tr><th>原稿</th><th>修订稿</th></tr>'
            + "".join(blocks)
            + "</table>"
            if blocks
            else "所选版本正文相同。"
        )
        self.diffhtml = (
            "<p>左　"
            + measurements.summary(a["story"])
            + "<br>右　"
            + measurements.summary(b["story"])
            + "</p>"
            + self.diffhtml
        )
        self.compare.setHtml(self.diffhtml)
        scores = [decision_score(v["evaluation"]) for v in (a, b)]
        delta = f"分差 {scores[1] - scores[0]:+.3f}    " if None not in scores else ""
        if delta and a["evaluation"].get("metric_profile") != b["evaluation"].get("metric_profile"):
            delta = "量表不同，不计算分差    "
        self.diffnote.setText(
            delta
            + ("右侧" + grade_verdict(b["accepted"], b["evaluation"]) + "    ")
            + self.reason(b)
        )

    def next_change(self):
        if self.anchors:
            self.compare.scrollToAnchor(self.anchors[self.anchor % len(self.anchors)])
            self.anchor += 1

    def export_diff(self):
        if self.after.currentIndex() < 0:
            return self.notice("请先保存版本")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出版本对比", "版本对比.html", "网页 (*.html)"
        )
        if path:
            Path(path).write_text(
                '<meta charset="utf-8"><style>body{font:16px/1.8 Microsoft YaHei;margin:4%}</style><h2>'
                + html.escape(self.p["title"])
                + "</h2>"
                + html.escape(
                    self.before.currentText() + " → " + self.after.currentText()
                )
                + "<p>"
                + html.escape(self.diffnote.text())
                + "</p>"
                + self.diffhtml,
                "utf8",
            )
            self.notice("已导出 " + path)

    def profile_ui(self, v, h):
        h.addWidget(button("＋ 添加角色", lambda: self.role(None)))
        h.addWidget(button("保存角色设置", self.apply_voice, "accent"))
        cols = pair(v)
        left = card(cols, "全剧角色", 3)
        self.roles = QListWidget()
        self.roles.setObjectName("roles")
        self.roles.currentRowChanged.connect(self.profile)
        left.addWidget(self.roles, 1)
        self.cloud_match = button("按画像智能选声", self.match, "plain")
        left.addWidget(self.cloud_match)
        self.design_button = button("按画像设计音色", self.design_reference, "plain")
        self.design_button.hide()
        left.addWidget(self.design_button)
        left.addWidget(button("管理参考语音库", self.manage_voices, "plain"))
        right = layout(vertical=True, space=16)
        cols.addLayout(right, 8)
        top = card(right)
        self.actor = label("", "h2")
        self.bio = label("", "hint")
        row(
            top,
            (self.actor, 1),
            button("编辑画像", lambda: self.role(self.active_role), "plain"),
            button("移除角色", self.remove_role, "danger"),
        )
        top.addWidget(self.bio)
        self.voice_list = QListWidget()
        self.voice_list.setObjectName("roles")
        self.voice_list.setMinimumHeight(178)
        bot = card(right, "", 1)
        row(
            bot,
            label("可选音色", "h2"),
            None,
            button("试听所选音色", self.try_voice, "plain"),
        )
        bot.addWidget(self.voice_list, 1)
        self.voice_tip = label("", "muted")
        bot.addWidget(self.voice_tip)
        self.voice_list.itemDoubleClicked.connect(lambda _: self.apply_voice())

    def profile(self, *args):
        if self.loading or not self.p or not self.roles.currentItem():
            return
        name = self.roles.currentItem().data(Qt.UserRole)
        self.active_role = name
        actors = self.p["story"]["characters"]
        c = next((x for x in actors if x["name"] == name), {})
        if local(self.cfg):
            gaps = voice_gaps(self.p, self.cfg, self.bank)
            total = len(speakers(self.p))
            self.sub[5].setText(f"发声角色 {total} 位　已就绪 {total - len(gaps)} 位")
            self.sub[5].setToolTip(describe_gaps(gaps))
        else:
            self.sub[5].setText(f"{len(actors)} 位对白角色与 1 位旁白")
            self.sub[5].setToolTip("")
        self.actor.setText(display(name) + "    " + c.get("occupation_or_role", ""))
        gender = {"male": "男", "female": "女"}.get(c.get("gender"), "未指定")
        age = {
            "child": "儿童",
            "teen": "少年",
            "young_adult": "青年",
            "adult": "成年",
            "middle_aged": "中年",
            "elderly": "老年",
        }.get(c.get("age_band"), "未指定")
        self.bio.setText(
            f"性别　{gender}　　 年龄段　{age}\n\n性格与表演方向　"
            + (c.get("personality") or "待补充")
            if c
            else "叙述场景与动作，保持中性语气与稳定语速。"
        )
        self.cloud_match.setVisible(not local(self.cfg))
        breeze = self.cfg.get("tts_engine") == "breeze"
        self.design_button.setVisible(breeze and (bool(c) or name == "narrator"))
        if breeze:
            from emotion_arc.breeze_cast import NARRATOR, design_prompt, reference_profile
            design = NARRATOR if name == "narrator" else reference_profile(c, self.p.get("cast"))
            self.design_button.setToolTip("音色设计指令　" + design_prompt(design))
        if local(self.cfg):
            self.voice_tip.setText(
                "参考录音在本机处理。选择音色后可试听，再保存到此角色。"
            )
            self.voice_list.clear()
            chosen = self.p.get("local_voices", {}).get(name)
            from emotion_arc.breeze_cast import ranked, match, label as voice_label
            entries = self.bank.entries()
            occupied = {v for n,v in self.p.get("local_voices",{}).items() if n != name}
            order = ranked(c, entries, occupied) if breeze else list(entries)
            if breeze and c and not any(match(c,x)[0] == "match" for x in entries.values()):
                self.voice_tip.setText("没有标签匹配的音色。可按画像设计，或导入并标注参考录音。")
            for key in order:
                entry = entries[key]
                desc = ""
                if breeze:
                    desc = "\n" + voice_label(entry) + "　·　" + match(c,entry)[1]
                    if entry.get("designed"):
                        desc += " · 设计音"
                    if key in occupied:
                        desc += " · 已占用"
                item = QListWidgetItem(
                    entry["name"]
                    + f"　{entry['seconds']:.1f} 秒"
                    + ("　·　当前使用" if key == chosen else "")
                    + desc
                )
                item.setToolTip(item.text())
                item.setData(Qt.UserRole, key)
                self.voice_list.addItem(item)
                if key == chosen:
                    self.voice_list.setCurrentItem(item)
            if not self.voice_list.count():
                self.voice_tip.setText("点击「管理参考语音库」导入录音。" + ("也可按画像设计音色。" if breeze else ""))
            return
        self.voice_tip.setText("试听将调用豆包朗读一句台词。")
        rec = assign(self.p["story"]).get(name)
        chosen = self.p["voices"].get(name, rec)
        self.voice_list.clear()
        for k in sorted(VOICES, key=lambda x: x != rec):
            users = "、".join(
                display(s) for s, v in self.p["voices"].items() if v == k and s != name
            )
            it = QListWidgetItem(
                ("推荐    " if k == rec else "        ")
                + VOICES[k]
                + ("    ·    当前使用" if k == chosen else "")
                + ("    ·    " + users + " 在用" if users else "")
            )
            it.setData(Qt.UserRole, k)
            self.voice_list.addItem(it)
            if k == chosen:
                self.voice_list.setCurrentItem(it)

    def design_reference(self):
        from emotion_arc.breeze_cast import NARRATOR, reference_profile
        actor = NARRATOR if self.active_role == "narrator" else next(
            (x for x in self.p["story"]["characters"] if x["name"] == self.active_role), None)
        if not actor or self.cfg.get("tts_engine") != "breeze":
            return
        self.design_actor = dict(name=actor["name"], seed=uuid.uuid4().int % 2**31,
                                 **reference_profile(actor, self.p.get("cast")))
        if self.active_role == "narrator":
            self.design_actor["narration"] = True
        self.start("test_design")

    def manage_voices(self):
        manage_bank(self, self.bank)
        if self.p:
            self.refresh(self.rows.currentRow())

    def voice_label(self, speaker):
        if local(self.cfg):
            key = self.p.get("local_voices", {}).get(speaker)
            return self.bank.entries().get(key, {}).get("name", "待绑定参考音色")
        return VOICES.get(self.p["voices"].get(speaker), "待选声")

    def apply_voice(self):
        if local(self.cfg) and self.voice_list.currentItem():
            voices = self.p.setdefault("local_voices", {})
            key = self.voice_list.currentItem().data(Qt.UserRole)
            if voices.get(self.active_role) != key:
                if self.cfg.get("tts_engine") == "breeze":
                    from emotion_arc.breeze_cast import match
                    actor = next((x for x in self.p["story"]["characters"] if x["name"] == self.active_role),{})
                    status, issue = match(actor, self.bank.entries()[key])
                    if status == "conflict" and not ask(self, "核对参考音色", issue + "，仍要为此角色使用该音色吗？"):
                        return
                self.unload()
                voices[self.active_role] = key
                self.p.update(audio={}, status="待确认配音")
                self.commit(True)
                self.refresh(self.rows.currentRow())
            return self.notice("已保存本地参考音色。")
        if self.voice_list.currentItem():
            self.set_voices(
                {
                    **self.p["voices"],
                    self.active_role: self.voice_list.currentItem().data(Qt.UserRole),
                }
            )
            self.notice("已保存角色音色。")

    def remove_role(self):
        name = self.active_role
        if name == "narrator" or any(
            s["speaker"] == name for s in self.p["story"]["segments"]
        ):
            return self.notice("旁白或正在使用的角色无法移除，请先调整发言人。")
        if ask(self, "移除角色", "确认移除 " + name + "？"):
            self.p["story"]["characters"] = [
                c for c in self.p["story"]["characters"] if c["name"] != name
            ]
            self.p["voices"].pop(name, None)
            self.p.get("local_voices", {}).pop(name, None)
            self.changed()
            self.refresh()

    def try_voice(self):
        if not self.voice_list.currentItem():
            return
        self.sample_voice = self.voice_list.currentItem().data(Qt.UserRole)
        self.sample_text = next(
            (
                s["text"][:65]
                for s in self.p["story"]["segments"]
                if s["speaker"] == self.active_role and s["text"].strip()
            ),
            "你好，这是我的声音。",
        )
        self.unload()
        self.start("test_voice")

    def sound_ui(self, v, h):
        h.addWidget(button("规划演绎", lambda: self.start("direct")))
        h.addWidget(button("确认并合成整剧", lambda: self.start("render"), "accent"))
        b = card(v)
        self.marker = label("", "badge")
        self.quality_button = button("配音质检", self.review_sound)
        row(
            b,
            label("全剧情绪曲线", "h2"),
            label("强度 0–1", "muted"),
            None,
            self.marker,
            self.quality_button,
        )
        self.curve = Chart(self, "arc")
        b.addWidget(self.curve)
        cols = pair(v)
        b = card(cols, "", 6)
        c = card(cols, "", 5)
        self.sfilter = QComboBox()
        self.sfilter.currentIndexChanged.connect(self.filter_lines)
        row(b, label("台词列表", "h2"), None, self.sfilter)
        self.audio_rows = QListWidget()
        self.audio_rows.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.audio_rows.setTextElideMode(Qt.ElideRight)
        self.audio_rows.setObjectName("rows")
        self.audio_rows.setMinimumHeight(172)
        b.addWidget(self.audio_rows, 1)
        self.audio_rows.currentRowChanged.connect(self.select_audio)
        self.audio_rows.itemDoubleClicked.connect(
            lambda it: self.jump(self.audio_rows.row(it))
        )
        row(
            c,
            label("本句演绎", "h2"),
            None,
            button("重配本句", lambda: self.start("redo"), "plain"),
        )
        self.params = {
            "emotion": combo(EMOTIONS),
            "intensity": spin(0, 1, 0.001),
            "speed": spin(0.9, 1.1, 0.001),
            "pause_after_s": spin(0, 2, 0.001),
            "delivery": QLineEdit(),
        }
        f = self.params
        row(c, label("情绪"), (f["emotion"], 1), label("强度"), (f["intensity"], 1))
        row(
            c,
            label("语速"),
            (f["speed"], 1),
            label("停顿 / 秒"),
            (f["pause_after_s"], 1),
        )
        self.channel_choices = {
            "live": "现场", "record": "录留言", "playback": "回放",
            "phone": "电话", "radio": "广播", "intercom": "对讲机",
        }
        self.channel_choice = combo({"": "自动", **self.channel_choices})
        self.channel_choice.setToolTip("发声方式跟随本句演绎保存。录留言保留现场原声，回放模拟扬声器。重新规划演绎会重置手动选择。")
        self.channel_choice.currentIndexChanged.connect(self.act_changed)
        self.channel_choice.setMinimumWidth(94)
        row(c, label("指令"), (f["delivery"], 1), self.channel_choice)
        self.delivery = label("", "muted")
        self.delivery.setMaximumHeight(39)
        c.addWidget(self.delivery)
        c.addStretch()
        row(
            c,
            (button("试听本句", lambda: self.start("preview")), 1),
            (button("保存演绎", self.save_act, "accent"), 1),
        )
        for key, w in f.items():
            sig = (
                w.currentIndexChanged
                if key == "emotion"
                else w.textEdited
                if key == "delivery"
                else w.valueChanged
            )
            sig.connect(self.act_changed)
        self.act_dirty = False
        self.syncing = False
        self.act_index = -1
        self.track = Chart(self, "track")
        d = card(v)
        d.addWidget(self.track)
        self.play_btn = button("播放", self.play, "accent")
        self.seek = QSlider(Qt.Horizontal)
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.time_label = label("", "muted")
        volume = QSlider(Qt.Horizontal)
        volume.setFixedWidth(86)
        volume.setRange(0, 100)
        volume.setValue(80)
        self.output.setVolume(0.8)
        volume.valueChanged.connect(lambda n: self.output.setVolume(n / 100))
        row(
            d,
            button("上一句", lambda: self.seek_line(-1), "plain"),
            self.play_btn,
            button("下一句", lambda: self.seek_line(1), "plain"),
            (self.seek, 1),
            self.time_label,
            label("音量", "muted"),
            volume,
        )

    def review_sound(self):
        if not self.p or self.proc:
            return
        if self.act_dirty:
            self.save_act()
        self.player.pause()
        from quality_ui import ReviewDialog
        dlg = ReviewDialog(self)
        dlg.exec()
        action = dlg.action
        dlg.deleteLater()
        if action == "settings":
            return self.configure_tts()
        if action:
            if action == "version":
                self.unload()
            self.commit(True)
            self.refresh(self.rows.currentRow())
            self.notice("整剧播放与导出版本已切换" if action=="version"
                        else "已保存本剧的读音配置，下一次质检合成生效")

    def update_quality_badge(self):
        info = self.p.get("audio", {}).get("quality", {})
        text = "配音质检"
        if info.get("completed"):
            text += " · " + ("手选版" if info.get("active")=="manual" else "原版" if info.get("active")=="before"
                            else f"采用 {info['summary']['changed']} 段")
            if info.get("active") == "after" and info["summary"].get("attention"):
                text += f" · 待复听 {info['summary']['attention']} 段"
        elif info.get("error"):
            text += " · 待复核"
        elif review_enabled(self.cfg):
            text += " · 已开启"
        self.quality_button.setText(text)

    def act_changed(self, *args):
        if not self.loading and not self.syncing:
            self.act_dirty = True

    def save_act(self):
        if self.act_index < 0:
            return
        try:
            self.ensure_plan()
        except ValueError:
            self.act_dirty = False
            raise
        item = self.p["plan"][self.act_index]
        changes = {}
        if self.cfg.get("tts_engine") == "breeze" and self.channel_choice.isEnabled():
            from services import engine_story
            from emotion_arc.voice_scene import scene_rows
            which = self.channel_choice.currentData()
            if which:
                s = scene_rows(engine_story(self.p))[self.act_index]
                changes["scene_choice"] = dict(s, channel=which)
            elif item.get("scene_choice"):
                changes["scene_choice"] = None
        for k, w in self.params.items():
            if w.isEnabled():
                changes[k] = (
                    w.currentData()
                    if k == "emotion"
                    else w.text()
                    if k == "delivery"
                    else w.value()
                )
        self.act_dirty = False
        if any(item.get(k) != v for k, v in changes.items()):
            if self.cfg.get("tts_engine") == "breeze":
                if any(k not in ("scene_choice", "pause_after_s") and item.get(k) != v
                       for k, v in changes.items()):
                    item["manual_acting"] = True
                if changes.get("pause_after_s", item["pause_after_s"]) != item["pause_after_s"]:
                    item["pause_locked"] = True
            item.update(changes)
            if self.cfg.get("tts_engine") == "breeze":
                from services import scene_bindings, engine_story
                scenes = scene_bindings(engine_story(self.p), self.p["plan"], self.p.get("scene_overrides"))
                from emotion_arc.breeze_acting import prepare_plan
                self.p["plan"] = prepare_plan(self.p["plan"], scenes)
            self.unload()
            self.p.update(audio={}, status="待确认配音")
            self.update_quality_badge()
            self.play_btn.setEnabled(False)
            self.commit(True)
        self.sub[6].setText(
            f"{self.rows.count()} 个片段    /    "
            + ("按音频时间定位" if self.p["audio"] else "按文本长度预览")
        )
        self.track.update()
        self.refresh_step()
        self.notice("已保存本句演绎。")

    def filter_lines(self, *args):
        if self.loading:
            return
        selected = self.sfilter.currentData()
        for j in range(self.audio_rows.count()):
            self.audio_rows.item(j).setHidden(
                bool(selected and self.audio_rows.item(j).data(Qt.UserRole) != selected)
            )

    def select_audio(self, i):
        if not self.loading and not self.syncing and i >= 0:
            self.rows.setCurrentRow(i)

    def audio_sync(self):
        if self.loading or not self.p or self.syncing:
            return
        i = self.rows.currentRow()
        if self.act_dirty:
            self.save_act()
        self.syncing = True
        try:
            self.audio_rows.setCurrentRow(i)
            self.act_index = i
            if i >= 0:
                self.audio_rows.scrollToItem(self.audio_rows.item(i))
            if i >= 0 and self.audio_rows.item(i).isHidden():
                self.sfilter.setCurrentIndex(0)
            self.track.update()
            self.curve.update()
            self.marker.setText("")
            self.delivery.clear()
            self.channel_choice.setVisible(self.cfg.get("tts_engine") == "breeze")
            self.channel_choice.setEnabled(False)
            for w in self.params.values():
                w.setEnabled(False)
            if i < 0:
                return
            who = self.p["story"]["segments"][i]["speaker"]
            self.marker.setText(f"第 {i + 1} 段    ·    " + display(who))
            data = (
                self.p["plan"][i]
                if self.p["plan"]
                else dict(
                    emotion="neutral",
                    speed=1,
                    intensity=0.25,
                    pause_after_s=0.25,
                    delivery="",
                )
            )
            for k, w in self.params.items():
                w.setEnabled(
                    bool(self.p["story"]["segments"][i]["text"].strip())
                    and (who != "narrator" or k == "pause_after_s")
                )
                if k == "emotion":
                    pick(w, data[k])
                elif k == "delivery":
                    w.setText(data.get(k, ""))
                else:
                    w.setValue(data[k])
            text = (
                self.voice_label(who)
                + "    "
                + str(data.get("reason", "未规划，使用中性演绎"))
            )
            if self.cfg.get("tts_engine") == "breeze":
                from emotion_arc.voice_scene import analyze
                scene = analyze(self.p["story"]["segments"], self.p.get("scene_overrides"))[i]
                label_text = ("现场收音" if scene.get("capture_mode") == "incidental"
                              else self.channel_choices[scene["channel"]])
                self.channel_choice.setItemText(0,"自动 · " + label_text)
                manual = data.get("scene_choice")
                channel = manual.get("channel","") if isinstance(manual,dict) else ""
                pick(self.channel_choice,channel if channel in self.channel_choices else "")
                self.channel_choice.setEnabled(who!="narrator" and bool(self.p["story"]["segments"][i]["text"].strip()))
                if scene.get("place"):
                    text = scene["place"] + " · " + text
                active = data.get("voice_scene") or scene
                if active.get("channel") == "playback":
                    frame = active.get("timeline", {})
                    if frame.get("recorded_at"):
                        text += " · 录制来源 " + frame["recorded_at"]
                    if frame.get("speaker_time_quote"):
                        text += " · 留言中说 " + frame["speaker_time_quote"]
                    if frame.get("time_cue"):
                        text += " · 收听场景 " + frame["time_cue"]["quote"]
                if data.get("pause_locked"):
                    text += " · 使用手工停顿"
                for note in data.get("acting_audit", {}).get("notes", []):
                    text += " · " + note
                if scene["evidence"]:
                    text += "  线索：" + "，".join(dict.fromkeys(e["quote"] for e in scene["evidence"]))
            self.delivery.setText(text[:40])
            self.delivery.setToolTip(text)
        finally:
            self.syncing = False

    def settings_ui(self, v, h):
        self.sub[7].setText("在线接口使用 HTTPS。本机兼容服务可填 http://127.0.0.1:端口/v1，无需鉴权时密钥留空。")
        h.addWidget(button("恢复默认配置", self.defaults))
        h.addWidget(button("保存设置", self.save_settings, "accent"))
        self.inputs = {}
        route = review_route(self.cfg)
        self.evaluation_route = combo({"codex": "Codex CLI · 账号额度", "api": "API / 本机接口"}, route)
        if route not in ("codex", "api"):
            self.evaluation_route.setCurrentIndex(-1)
        self.evaluation_route.setAccessibleName("评审通道")
        self.evaluation_route.setToolTip("使用本机已登录的 Codex 账号进行 GPT 评审和修订核验。不会回退到 API。")
        for k, name in [
            ("writer", "写作与修订"),
            ("evaluator", "评审与核验"),
            ("doubao", "豆包在线服务"),
        ]:
            b = card(v, "", 1)
            row(
                b,
                label(name, "h2"),
                self.evaluation_route if k == "evaluator" else label(
                    {"writer": "写作与导演", "doubao": "豆包"}[k], "badge",
                ),
                None,
                button(
                    "保存并测试连接  →",
                    lambda role=k: self.save_settings(role),
                    "plain",
                ),
            )
            model = QLineEdit(self.cfg.get(k, "seed-tts-2.0"))
            url = QLineEdit(self.cfg.get(k + "_url", "豆包语音服务  ·  32 kHz"))
            model.setReadOnly(k == "doubao")
            url.setReadOnly(k == "doubao")
            if k != "doubao":
                url.setToolTip("支持 OpenAI 兼容接口。本机示例 http://127.0.0.1:8000/v1")
            key = QLineEdit()
            key.setEchoMode(QLineEdit.Password)
            key.setPlaceholderText("密钥留空沿用已保存值")
            self.inputs[k] = (model, url, key)
            remove = button("移除", lambda r=k: self.drop_key(r), "danger")
            fields = row(b, (model, 3), (url, 5), (key, 3), remove)
            if k == "evaluator":
                url.setPlaceholderText("填写 HTTPS 接口或本机地址")
                if route == "codex":
                    model.setText(self.cfg.get("evaluator_api_model") or DEFAULTS["evaluator"])
                self.evaluation_api_fields = (model, url, key, remove)
                self.codex_info = label(
                    "gpt-6-sol　使用本机 Codex 已登录的 ChatGPT 账号，失败时停止，不调用评审 API。", "muted"
                )
                fields.addWidget(self.codex_info, 1)
                self.evaluation_route.currentIndexChanged.connect(self.show_evaluation_route)
                self.show_evaluation_route()
        b = card(v, "语音后端与克隆")
        self.engine_status = label(
            ENGINES.get(self.cfg.get("tts_engine", "breeze"), "豆包在线合成"), "badge"
        )
        row(
            b,
            (self.engine_status, 1),
            button("模型与运行环境", self.configure_tts),
            button("参考语音库", self.manage_voices),
        )
        b = card(v, "本地存储与安全")
        self.dest = QLineEdit(self.cfg.get("destination", ""))
        self.dest.setPlaceholderText("默认导出到作品库")
        row(
            b,
            label("导出位置"),
            (self.dest, 1),
            button("选择目录", self.destination),
            button(
                "打开作品库",
                lambda: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(self.lib.root))
                ),
                "plain",
            ),
            button("清理片段缓存", self.clean_cache),
        )
        b.addWidget(
            label(
                "密钥按地址存入 Windows 凭据管理器。在线任务会发送相关内容，测试连接可能产生费用。",
                "muted",
            )
        )
        v.addStretch()

    def show_evaluation_route(self):
        cli = self.evaluation_route.currentData() == "codex"
        for widget in self.evaluation_api_fields:
            widget.setVisible(not cli)
        self.codex_info.setVisible(cli)

    def configure_tts(self):
        change = clone_settings(self, self.cfg)
        if change is None:
            return
        cfg = {**self.cfg, **change}
        save(self.configfile, cfg)
        self.cfg = cfg
        self.engine_status.setText(ENGINES[cfg["tts_engine"]])
        if self.p:
            self.refresh(self.rows.currentRow())
        self.notice(
            "语音后端已保存。"
            + ("请在角色画像中为角色与旁白绑定参考音色。" if local(cfg) else "")
        )

    def destination(self):
        path = QFileDialog.getExistingDirectory(self, "选择默认导出目录")
        if path:
            self.dest.setText(path)

    def defaults(self):
        self.evaluation_route.setCurrentIndex(self.evaluation_route.findData(DEFAULTS["evaluator_route"]))
        for k, (model, url, key) in self.inputs.items():
            if k in DEFAULTS:
                model.setText(DEFAULTS[k])
                url.setText(DEFAULTS[k + "_url"])
            key.clear()
        self.dest.clear()
        self.notice("已载入默认写作和评审配置，保存后生效。语音后端与已存凭据不变。")

    def drop_key(self, k):
        model, url, key = self.inputs[k]
        if ask(self, "删除凭据", "从 Windows 凭据管理器移除此接口的密钥？"):
            credential(k, "" if k == "doubao" else url.text().strip(), "")
            key.clear()
            self.notice("已移除密钥")

    def save_settings(self, test=None):
        from audio_drama.model_router import local_endpoint

        cfg = {**self.cfg, "destination": self.dest.text().strip(),
               "evaluator_route": self.evaluation_route.currentData()}
        if cfg["evaluator_route"] not in ("codex", "api"):
            raise ValueError("请在系统设置中明确选择评审通道")
        for k, (model, url, key) in self.inputs.items():
            if k == "doubao":
                continue
            if k == "evaluator" and cfg["evaluator_route"] == "codex":
                cfg["evaluator"] = DEFAULTS["evaluator"]
                if review_route(self.cfg) == "api":
                    cfg["evaluator_api_model"] = self.cfg["evaluator"]
                continue
            if not url.text().strip():
                raise ValueError("请填写评审接口地址或选择 Codex CLI" if k == "evaluator" else "请填写写作接口地址")
            local_endpoint(url.text().strip())
            if not model.text().strip():
                raise ValueError("请填写模型名称")
            cfg[k] = model.text().strip()
            cfg[k + "_url"] = url.text().strip()
        for k, (_, _, key) in self.inputs.items():
            if k == "evaluator" and cfg["evaluator_route"] == "codex":
                key.clear()
                continue
            if key.text().strip():
                credential(k, cfg.get(k + "_url", ""), key.text().strip())
                key.clear()
        save(self.configfile, cfg)
        self.cfg = cfg
        self.show_model_routes()
        if self.p:
            self.summary()
        self.notice("设置已保存。评审与核验 · " + self.route_label("evaluator"))
        if test:
            self.start("test_" + test)

    def menu(self, key):
        p = self.lib.load(key)
        m = QMenu(self)
        for a in (
            "重命名",
            "复制作品",
            "取消归档" if self.archived else "归档",
            "删除作品",
        ):
            m.addAction(a)
        from PySide6.QtGui import QCursor

        action = m.exec(QCursor.pos())
        if not action:
            return
        name = action.text()
        if name == "重命名":
            title, ok = QInputDialog.getText(self, name, "作品名", text=p["title"])
            if ok and title.strip():
                p["title"] = title.strip()
                p["story"]["title"] = p["title"]
                self.lib.store(p, key)
        elif name == "复制作品":
            p["title"] += " · 副本"
            other = self.lib.store(p)
            if p["audio"] and not p["audio"]["file"].startswith("demo"):
                source = media_file(p, self.lib.root / key)
                if source:
                    (self.lib.root / other).mkdir(exist_ok=True)
                    shutil.copyfile(source, self.lib.root / other / source.name)
        elif name == "删除作品":
            if ask(self, name, "确定永久删除此作品和本地片段缓存？"):
                self.lib.erase(key)
                folder = self.lib.root / key
                if (
                    folder.is_dir()
                    and folder.resolve().parent == self.lib.root.resolve()
                ):
                    shutil.rmtree(folder)
        else:
            self.lib.archive(key, not self.archived)
        self.cards()

    def import_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择剧本或实验记录", "", "剧本文件 (*.json *.txt)"
        )
        if path:
            self.open(self.lib.store(imported(path)))

    def open(self, key):
        self.commit()
        self.unload()
        self.key = key
        self.folder = self.lib.root / key
        self.folder.mkdir(exist_ok=True)
        self.p = self.lib.load(key)
        pin_legacy_review(self.p)
        self.p.setdefault("auto_review", True)
        self.p.setdefault("active_revision", True)

        self.active_role = ""
        self.refresh()
        self.go(2 if self.rows.count() else 1)
        last = self.lib.db.execute(
            "SELECT id,kind,state FROM jobs WHERE project=? ORDER BY rowid DESC LIMIT 1",
            (self.key,),
        ).fetchone()
        if last and last[2] in ("中断", "失败", "已取消"):
            cp = self.folder / "jobs" / (last[0] + ".checkpoint")
            if cp.exists():
                old = read(cp)
                if old["story"] != self.p["story"] and ask(
                    self, "恢复进度", "发现上次中断前的检查点，是否恢复到此版本？"
                ):
                    self.p = old
                    self.commit(True)
                    self.refresh()
            self.notice(
                "上次任务" + last[2] + "。可从保留稿继续优化，合成将复用已完成片段。"
            )

    def refresh(self, index=0):
        p = self.p
        self.loading = True
        self.title.setText("/    " + p["title"])
        self.note.setText("已保存" if not self.dirty else "编辑中")

        self.act_dirty = False
        for k, w in self.fields.items():
            val = p.get(k, True)
            if k in ("auto_review", "active_revision"):
                w.setChecked(val)
            elif k == "genre":
                w.setCurrentText(val)
            elif k in ("limit", "threshold", "target"):
                w.setValue(val)
            elif k == "title":
                w.setText(val)
            else:
                w.setPlainText(val)
        self.sfilter.clear()
        self.sfilter.addItem("全部角色", "")
        self.audio_rows.clear()
        for i, x in enumerate(p["story"]["segments"]):
            it = QListWidgetItem(
                f"{i + 1:02}    " + display(x["speaker"]) + "     " + x["text"]
            )
            it.setData(Qt.UserRole, x["speaker"])
            it.setToolTip(x["text"])
            self.audio_rows.addItem(it)
        self.roles.clear()
        self.speaker.clear()
        for name in ["narrator"] + [c["name"] for c in p["story"]["characters"]]:
            self.speaker.addItem(display(name), name)
            item = QListWidgetItem(display(name) + "\n" + self.voice_label(name))
            item.setData(Qt.UserRole, name)
            self.roles.addItem(item)
        self.rows.clear()
        for i, row in enumerate(p["story"]["segments"]):
            item = QListWidgetItem()
            self.rows.addItem(item)
            self.decorate(item, i, row)
        self.generate.setText(
            ("另建初稿" if self.rows.count() else "生成初稿")
            + ("并评审" if p.get("auto_review", True) else "")
        )
        for j in range(self.roles.count()):
            name = self.roles.item(j).data(Qt.UserRole)
            self.sfilter.addItem(display(name), name)
        self.roles.setCurrentRow(
            next(
                (
                    j
                    for j in range(self.roles.count())
                    if self.roles.item(j).data(Qt.UserRole) == self.active_role
                ),
                1 if self.roles.count() > 1 else 0,
            )
        )
        self.sub[6].setText(
            f"{self.rows.count()} 个片段    /    "
            + (
                "成品 · " + ENGINES.get(p["audio"].get("backend", "doubao"), "未知")
                if p["audio"]
                else "按文本长度预览"
            )
            + "    /    当前合成 · "
            + ENGINES.get(self.cfg.get("tts_engine", "breeze"), "未知")
        )
        self.update_quality_badge()
        self.batch_ids = review_batches(p["history"])
        self.selected_batch = max(self.batch_ids, default=0)
        for box in [self.before, self.after, self.version]:
            box.clear()
            for i, r in enumerate(p["history"]):
                score = decision_score(r["evaluation"])
                score = "" if score is None else f"{score:.3f}"
                box.addItem(
                    f"{i + 1} · {r['label']}  {score} "
                    + grade_verdict(r["accepted"], r["evaluation"]),
                    i,
                )
            selected = 0 if box is self.before else box.count() - 1
            if box is self.version:
                saved_review = current_review(p)
                selected = next(
                    (
                        i
                        for i in reversed(range(box.count()))
                        if (p["history"][i] is saved_review if saved_review else p["history"][i]["accepted"])
                    ),
                    selected,
                )
            box.setCurrentIndex(selected)
        self.curve.points = p["arc"].get("arc", [])
        self.curve.update()
        self.loading = False
        self.rows.setCurrentRow(min(max(0, index), self.rows.count() - 1))
        self.show_line(self.rows.currentRow())
        self.summary()
        self.profile()
        self.review()
        self.diff()
        self.play_btn.setEnabled(bool(media_file(p, self.folder)))
        self.time_label.setText(
            "00:00 / " + clock(p["audio"].get("duration", 0) * 1000)
        )

    def decorate(self, item, index, row):
        item.setText(f"{index + 1:02}    {display(row['speaker'])}     " + row["text"])
        item.setForeground(
            QColor("#636d80" if row["speaker"] == "narrator" else "#202b49")
        )

    def summary(self):
        a, b = bounds(self.p)
        n = size(self.p["story"])
        self.count.setText(
            f"{n} 字符   ·   {len(self.p['story']['segments'])} 段   ·   目标 {a}–{b}"
        )
        self.count.setStyleSheet(
            "color:#ab5414" if not a <= n <= b else "color:#557569"
        )
        score = current_score(self.p)
        self.range_label.setText(f"验收范围 {a}–{b} 字符，含标点")
        self.refresh_step()
        status = (
            f"判定分 {score:.3f} / 5    " + ("文本已达标" if text_ready(self.p) else "文本待审")
            if score is not None
            else "当前稿待评审"
        )
        self.grade.setText(status + "    ·    下次评审用" + self.route_label("evaluator"))

    def show_line(self, i):
        if self.loading or not self.p:
            return
        self.loading = True
        try:
            rows = self.p["story"]["segments"]
            self.line_no.setText(f"第 {i + 1} 段  /  共 {len(rows)} 段")
            self.hint.setText(
                "请点击插入片段，或在创作配置中生成初稿。"
                if i < 0
                else self.playback_hint()
            )
            if i < 0:
                self.audio_sync()
            self.text.setEnabled(0 <= i < len(rows))
            self.speaker.setEnabled(self.text.isEnabled())
            if not 0 <= i < len(rows):
                self.text.clear()
                self.delivery.setText("选择一句台词开始。")
                return
            row = rows[i]
            self.speaker.setCurrentIndex(self.speaker.findData(row["speaker"]))
            self.text.setPlainText(row["text"])
            self.describe(i)
        finally:
            self.loading = False
            self.audio_sync()

    def playback_hint(self):
        if media_file(self.p, self.folder):
            return "双击正文可从本段播放已合成的整剧。"
        return "当前没有整剧音频，可先选声并合成。"

    def describe(self, i):
        self.audio_sync()
        self.hint.setText(
            "本段已编辑，请重新评审。"
            if self.dirty
            else self.playback_hint()
        )
        for h in reversed(self.p["history"]):
            if h["story"] == self.p["story"] and h["evaluation"]:
                for x in h["evaluation"].get("issues", []):
                    if i + 1 in x.get("segment_ids", []):
                        self.hint.setText("评审提示　" + x.get("action", ""))
                break

    def edit_line(self):
        i = self.rows.currentRow()
        if self.loading or i < 0 or not self.p:
            return
        r = self.p["story"]["segments"][i]
        speaker = self.speaker.currentData()
        r.update(
            text=self.text.toPlainText(),
            speaker=speaker,
            type="narration" if speaker == "narrator" else "dialogue",
        )
        self.decorate(self.rows.item(i), i, r)
        self.audio_rows.item(i).setText(self.rows.item(i).text())
        self.audio_rows.item(i).setData(Qt.UserRole, speaker)
        previous = self.p["plan"]
        self.changed()
        if previous and r["text"].strip():
            from services import engine_story
            from emotion_arc.performance_plan import build_performance_plan

            try:
                neutral = build_performance_plan(
                    engine_story(self.p), self.p["voices"], contextual=False
                )
                for j, entry in enumerate(previous):
                    if j == i or any(
                        ref["index"] == i + 1 for ref in entry.get("event_evidence", [])
                    ):
                        previous[j] = neutral[j]
                self.p["plan"] = previous
                self.notice(
                    "已重置本句及引用它的演绎设置。其余台词可复用，完整曲线可重新预测。"
                )
            except ValueError:
                pass
        self.describe(i)

    def changed(self):
        self.unload()
        self.p.update(status="待重新评审", stop="")
        self.sub[6].setText("按文本长度预览，合成后可按时间定位。")
        self.notice("文本已改动，历史评分仅适用于相应版本。")
        clear_media(self.p)
        self.curve.points = []
        self.curve.update()
        self.dirty = True
        self.play_btn.setEnabled(False)
        self.note.setText("编辑中")
        self.summary()
        self.save_timer.start(450)

    def commit(self, force=False):
        if self.p and (self.dirty or force):
            self.lib.store(self.p, self.key)
            self.dirty = False
            self.note.setText("已保存")

    def bookmark(self):
        snapshot(self.p, "手动保存", reason="用户保存当前文本")
        self.commit(True)
        self.refresh(self.rows.currentRow())

    def operate(self, action):
        rows = self.p["story"]["segments"]
        i = self.rows.currentRow()
        if action == "add":
            i += 1
            rows.insert(i, segment())
            self.p["voices"].setdefault("narrator", next(iter(VOICES)))
        elif i < 0:
            return
        elif action == "split":
            pos = self.text.textCursor().position()
            text = rows[i]["text"]
            pos = len(text.encode("utf-16-le")[: 2 * pos].decode("utf-16-le", "ignore"))
            if not 0 < pos < len(text):
                return self.notice("请把光标放在需要拆分的正文中间")
            rows.insert(i + 1, segment(text[pos:], rows[i]["speaker"]))
            rows[i]["text"] = text[:pos]
            i += 1
        elif action == "merge":
            if i + 1 >= len(rows) or rows[i]["speaker"] != rows[i + 1]["speaker"]:
                return self.notice("只能与下一段同一说话人的台词合并")
            rows[i]["text"] += rows.pop(i + 1)["text"]
        elif action == "delete":
            if rows[i]["text"] and not ask(self, "删除片段", "确认删除所选片段？"):
                return
            rows.pop(i)
        else:
            j = i + (-1 if action == "up" else 1)
            if not 0 <= j < len(rows):
                return
            rows[i], rows[j] = rows[j], rows[i]
            i = j
        self.p["story"]["story_core"] = {}
        self.changed()
        self.refresh(i)
        self.text.setFocus()

    def role(self, name):
        story = self.p["story"]
        c = next((c for c in story["characters"] if c["name"] == name), None)
        suggested = next(
            (v for v in list(VOICES)[1:] if v not in self.p["voices"].values()), None
        )
        voice = self.p["voices"].get(
            name,
            (suggested or next(iter(VOICES)))
            if name != "narrator"
            else next(iter(VOICES)),
        )
        v = character(
            self,
            None if name == "narrator" else c or person(""),
            voice,
            local_mode=local(self.cfg),
        )
        if not v:
            return
        voice = v.pop("voice", voice)
        new = v.get("name", "narrator")
        if name != "narrator" and (
            not new
            or new in ("旁白", "narrator")
            or any(x["name"] == new and x != c for x in story["characters"])
        ):
            raise ValueError("请填写不重复的角色名")
        if name != "narrator" and (not c or any(c[k] != a for k, a in v.items())):
            if not c:
                c = person(new)
                story["characters"].append(c)
            c.update(v)
            for row in story["segments"]:
                if row["speaker"] == name:
                    row["speaker"] = new
            story["story_core"] = {}
            self.changed()
        voices = dict(self.p["voices"])
        voices.pop(name, None)
        voices[new] = voice
        if name != new and name in self.p.get("local_voices", {}):
            self.p["local_voices"][new] = self.p["local_voices"].pop(name)
        self.active_role = new
        self.set_voices(voices)

    def set_voices(self, voices):
        if self.p["voices"] != voices:
            self.unload()
            self.p.update(voices=voices, audio={}, status="待确认配音")
            for r in self.p["plan"]:
                r["voice"] = voices[r["speaker"]]
        self.commit(True)
        self.refresh(self.rows.currentRow())

    def match(self):
        if ask(self, "智能选声", "根据角色画像重新分配全部音色？"):
            self.set_voices(assign(self.p["story"]))

    def restore(self):
        if self.after.currentIndex() < 0:
            return
        if not ask(self, "恢复版本", "保存当前稿并恢复所选版本？"):
            return
        v = self.p["history"][self.after.currentIndex()]
        snapshot(self.p, "恢复前备份")
        self.p["story"] = copy.deepcopy(v["story"])
        self.p["voices"] = assign(self.p["story"])
        self.changed()
        snapshot(self.p, "历史恢复", reason="从历史版本恢复，等待重新评审")
        self.commit(True)
        self.go(2)
        self.refresh()

    def locate(self, url):
        i = self.version.currentIndex()
        v = self.p["history"][i]
        rows = v["story"]["segments"]
        n = next((j for j, r in enumerate(rows) if r["segment_id"] == url.path()), None)
        if n is None:
            return
        if v["story"] == self.p["story"]:
            self.go(2)
            self.rows.setCurrentRow(n)
        else:
            self.changes.setChecked(False)
            self.go(4)
            self.after.setCurrentIndex(i)
            cur = self.compare.document().find(rows[n]["text"])
            if not cur.isNull():
                self.compare.setTextCursor(cur)
            self.notice("证据来自历史稿，第 " + str(n + 1) + " 段")

    def ensure_plan(self):
        if not self.p["plan"]:
            from emotion_arc.performance_plan import build_performance_plan
            from services import engine_story

            self.p["plan"] = build_performance_plan(
                engine_story(self.p), self.p["voices"], contextual=False
            )
            self.commit(True)

    def confirm_render(self, estimate):
        count, chars = estimate["count"], estimate["chars"]
        cast = "\n".join(
            display(k) + "   " + self.voice_label(k)
            for k in speakers(self.p)
        )
        if self.cfg.get("tts_engine") == "breeze":
            from emotion_arc.breeze_cast import match
            local_bank = self.bank.entries()
            issues = []
            for actor in self.p["story"]["characters"]:
                if actor["name"] not in speakers(self.p):
                    continue
                key = self.p.get("local_voices",{}).get(actor["name"])
                state, note = match(actor,local_bank.get(key,{}))
                if state in ("conflict","unknown"):
                    issues.append(actor["name"] + " " + note)
            if issues:
                cast += "\n请复听  " + "，".join(issues)
        text = (
            f"正文 {size(self.p['story'])} 字符，待合成 {count} 个不同片段、{chars} 字符。\n"
            + cast
        )
        if estimate["quality"]:
            rounds = self.cfg.get("quality_rounds", 2)
            text += f"\n配音质检已开启。以上为原版估算，另对疑似问题片段最多重配 {rounds} 轮，保留两版整剧。"
        if not self.p["arc"]:
            text += "\n当前使用中性或手动计划。"
        if not text_ready(self.p):
            text += "\n请确认已人工审阅当前稿。"
        if ask(
            self,
            "确认本地克隆合成" if local(self.cfg) else "确认调用豆包合成",
            text + "\n是否继续？",
        ):
            self.start("render", confirmed=True)

    def start(self, mode, *, confirmed=False):
        if self.proc:
            return
        if self.act_dirty:
            self.save_act()
        if (
            self.p
            and mode in ("preview", "redo", "render", "direct")
            and not self.rows.count()
        ):
            return self.notice("请先生成或导入剧本。")
        index = -1
        testing = mode.startswith("test_")
        if not testing:
            if mode == "generate":
                if not self.p["premise"]:
                    self.go(1)
                    if not self.p["premise"]:
                        return self.notice("请先填写故事创意")
            else:
                validate(self.p["story"])
            if mode in ("render", "preview", "redo"):
                if mode != "render":
                    index = self.rows.currentRow()
                    if index < 0:
                        return
                gaps = voice_gaps(self.p, self.cfg, self.bank, index)
                if gaps:
                    self.go(5)
                    self.focus_voice_gap(gaps)
                    return self.notice("请先补齐参考音色　" + describe_gaps(gaps))
                self.ensure_plan()
                if mode == "redo" and self.cfg.get("tts_engine") == "breeze":
                    replay = self.p["plan"][index].get("replay_of")
                    if replay:
                        return self.notice("本段是录音回放，请重配原录音段 " + replay + "，回放会同步更新。")
                if mode == "render" and not confirmed:
                    mode = "estimate"
            if (
                mode == "direct"
                and self.p["plan"]
                and not ask(
                    self, "重新规划", "覆盖当前逐句演绎设置并重新预测情绪曲线？"
                )
            ):
                return
            if mode in ("check", "optimize") and (
                not self.p["history"]
                or self.p["history"][-1]["story"] != self.p["story"]
            ):
                snapshot(self.p, "人工编辑稿")
            self.commit(True)
            if mode != "estimate":
                self.unload()
        self.jobid = uuid.uuid4().hex
        self.mode = mode
        root = self.lib.root if testing else self.folder
        self.request = root / "jobs" / (self.jobid + ".json")
        save(
            self.request,
            dict(
                mode=mode,
                project=dict(voice=self.sample_voice, text=self.sample_text)
                if mode == "test_voice"
                else self.design_actor if mode == "test_design"
                else None
                if testing
                else self.p,
                config=self.cfg,
                index=index,
            ),
        )
        self.lib.job(self.jobid, "" if testing else self.key, mode, "运行中")
        self.proc = QProcess(self)
        self.proc.setStandardOutputFile(QProcess.nullDevice())
        self.proc.setStandardErrorFile(QProcess.nullDevice())
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.job_error)
        self.cancelled = False
        self.set_busy(True)
        self.notice(
            "正在核对语音服务与缓存…" if mode == "estimate" else
            "正在准备本地模型…"
            if local(self.cfg) and mode in ("test_design", "test_voice", "preview", "redo", "render")
            else "正在连接服务，稍后可查看进度…"
        )
        self.job_started = time.monotonic()
        self.poll_timer.start(400)
        args = [] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())]
        self.proc.start(sys.executable, args + ["--job", str(self.request)])

    def set_busy(self, busy):
        for w in (self.stack, self.sidebar, self.top):
            w.setEnabled(not busy)
        self.stop_button.setVisible(busy)
        self.refresh_step()

    def job_error(self, code):
        if code == QProcess.FailedToStart:
            self.finished()

    def poll(self):
        state = self.request.with_suffix(".state")
        if state.exists():
            value = read(state)
            elapsed = clock((time.monotonic() - self.job_started) * 1000)
            self.notice(
                value["message"]
                if value.get("done") or value.get("error")
                else f"已用 {elapsed}    ·    {value['message']}"
            )
        cp = self.request.with_suffix(".checkpoint")
        if cp.exists() and self.p:
            stamp = cp.stat().st_mtime_ns
            if getattr(self, "last_checkpoint", None) == (self.jobid, stamp):
                return
            p = read(cp)
            self.last_checkpoint = (self.jobid, stamp)
            if p != self.p:
                self.p = p
                self.commit(True)
                self.refresh()
                if self.mode == "generate":
                    page = (
                        3 if any(row.get("evaluation") for row in p["history"]) else 2
                    )
                    self.stack.setCurrentIndex(page)
                    for idx, b in enumerate(self.nav):
                        b.setChecked(idx == page)

    def finished(self, *args):
        self.poll_timer.stop()
        self.poll()
        state = self.request.with_suffix(".state")
        result = read(state) if state.exists() else {}
        self.proc.deleteLater()
        self.proc = None
        self.set_busy(False)
        status = (
            "已取消" if self.cancelled else "完成" if result.get("done") else "失败"
        )
        if (
            status == "完成"
            and result.get("project")
            and not self.mode.startswith("test_")
        ):
            self.p = result["project"]
            self.commit(True)
            self.refresh(self.rows.currentRow())
            if result.get("audio"):
                self.load_sound(Path(result["audio"]), self.mode != "render")
        if status == "完成":
            if self.mode == "generate":
                self.go(3 if self.p.get("auto_review", True) else 2)
            if self.mode == "test_voice":
                self.load_sound(Path(result["audio"]), True)
            if self.mode == "test_design":
                from emotion_arc.breeze_cast import profile
                path = Path(result["audio"])
                actor = self.design_actor
                self.load_sound(path, True)
                if ask(self, "试听设计音色", f"请听完再决定是否保存，核对年龄感和读音。\n\n{result['text']}\n\n加入语音库后可修改标签，角色绑定保持不变。"):
                    try:
                        name = actor["name"] + " · 设计 " + self.jobid[:6]
                        self.bank.add(path, name, result["text"], designed=True, **profile(actor))
                        self.profile()
                        result["message"] = "已加入语音库，选中试听后可保存到角色。"
                    except (OSError, ValueError, RuntimeError) as exc:
                        result["message"] = "保存失败，" + str(exc)
                else:
                    result["message"] = "未加入语音库，可重新设计。"
        msg = result.get("message", "")
        if status == "已取消":
            msg = "任务已停止，保留最近一次有效检查点"
        if status != "完成" and self.p and self.p["status"] == "评审中":
            self.p["status"] = "任务中断 · 已保留"
            self.commit(True)
            self.refresh()
        if status == "失败" and not result.get("error"):
            msg = "任务意外退出，可从当前保留稿重试。"
        self.lib.job(
            self.jobid,
            "" if self.mode.startswith("test_") else self.key,
            self.mode,
            status,
            msg,
        )
        self.notice(msg)
        if status == "完成":
            self.request.unlink(missing_ok=True)
            self.request.with_suffix(".checkpoint").unlink(missing_ok=True)
            state.unlink(missing_ok=True)
            if self.mode == "estimate":
                self.confirm_render(result["estimate"])

    def cancel(self):
        if self.proc:
            self.cancelled = True
            self.proc.kill()

    def unload(self):
        self.player.stop()
        self.player.setSource(QUrl())
        self.previewing = False
        self.seek.setValue(0)
        self.time_label.setText("00:00 / 00:00")

    def update_button(self, *args):
        self.play_btn.setText(
            "暂停"
            if self.player.playbackState() == QMediaPlayer.PlayingState
            else "播放"
        )

    def load_sound(self, path, preview=False):
        self.previewing = preview
        self.play_btn.setEnabled(True)
        self.player.setSource(QUrl.fromLocalFile(str(path.resolve())))
        self.player.play()

    def media_status(self, status):
        if status == QMediaPlayer.EndOfMedia and self.previewing:
            self.unload()
            self.play_btn.setEnabled(bool(self.p and media_file(self.p, self.folder)))
            if self.p:
                self.time_label.setText(
                    "00:00 / " + clock(self.p["audio"].get("duration", 0) * 1000)
                )

    def play(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        elif self.player.source().isEmpty() or (
            self.previewing and self.player.mediaStatus() == QMediaPlayer.EndOfMedia
        ):
            f = media_file(self.p, self.folder)
            if f:
                self.load_sound(f)
        else:
            self.player.play()

    def position(self, ms):
        if not self.p:
            return
        duration = self.player.duration()
        self.seek.setRange(0, min(2147483647, duration))
        if not self.seek.isSliderDown():
            self.seek.setValue(ms)
        self.time_label.setText(clock(ms) + " / " + clock(duration))
        if self.previewing or not self.p["audio"] or self.player.source().isEmpty():
            return
        row = bisect.bisect_right(self.p["audio"]["starts"], ms) - 1
        if row >= 0 and self.rows.currentRow() != row:
            self.rows.setCurrentRow(row)

    def seek_line(self, d):
        self.jump(self.rows.currentRow() + d)

    def jump(self, i):
        if not self.p["audio"]:
            return self.notice("此稿还没有整剧音频")
        starts = self.p["audio"]["starts"]
        if not 0 <= i < len(starts):
            return
        f = media_file(self.p, self.folder)
        if f:
            if self.player.source().isEmpty() or self.previewing:
                self.load_sound(f)
            self.player.setPosition(starts[i])
            self.player.play()

    def export_file(self):
        if self.act_dirty:
            self.save_act()
        self.commit()
        name = re.sub(r'[\\/:*?"<>|]', "_", self.p["title"])[:80]
        folder = Path(self.cfg.get("destination") or self.lib.root)
        has_audio = bool(media_file(self.p, self.folder))
        filters = ";;".join(
            f"{text} (*.{ext})"
            for text, ext in [
                ("Word 剧本", "docx"),
                ("纯文本", "txt"),
                ("工程与版本记录", "json"),
                ("评审报告", "html"),
                ("整剧 WAV", "wav"),
                ("整剧 MP3", "mp3"),
                ("时间轴字幕", "srt"),
            ]
            if has_audio or ext not in {"wav", "mp3", "srt"}
        )
        f, selected = QFileDialog.getSaveFileName(
            self, "导出作品", str(folder / name), filters
        )
        if not f:
            return
        if not Path(f).suffix:
            f += "." + selected.split("*.")[-1][:-1]
        export(self.p, self.folder, f)
        self.notice("已导出到 " + f)

    def clean_cache(self):
        if ask(
            self,
            "清理片段缓存",
            "删除工作区全部单句试听与合成缓存？再次合成会重新请求服务。整剧文件将保留。",
        ):
            for key, _, p in self.lib.items() + self.lib.items(True):
                cache = self.lib.root / key / "cache"
                if (
                    cache.is_dir()
                    and cache.resolve().parent.parent == self.lib.root.resolve()
                ):
                    shutil.rmtree(cache)
            for path in (self.lib.root / "jobs").glob("*.wav"):
                if re.fullmatch(r"[0-9a-f]{32}", path.stem):
                    path.unlink(missing_ok=True)
            self.notice("已清理片段缓存")

    def closeEvent(self, e):
        if self.proc:
            if not ask(self, "停止任务", "停止当前任务并保存有效进度后退出？"):
                e.ignore()
                return
            proc = self.proc
            self.cancel()
            proc.waitForFinished(4000)
        if self.act_dirty:
            try:
                self.save_act()
            except ValueError:
                if not ask(self, "演绎未保存", "正文不完整，放弃本句演绎修改并退出？"):
                    e.ignore()
                    return
        self.commit()
        self.player.stop()
        e.accept()


def main():
    if "--self-test" in sys.argv:
        qa_home = os.getenv("ITERDRAMA_HOME")
        if not os.getenv("ITERDRAMA_QA") or not qa_home:
            return 4
        if (Path(qa_home) / "IterDrama" / "library.sqlite").exists():
            return 4  # never run a destructive acceptance script in an existing library
    app = QApplication(sys.argv)
    app.setApplicationName("IterDrama")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyleSheet((ASSETS / "studio.qss").read_text(encoding="utf8"))
    sys.excepthook = error_box
    base = (
        Path(
            os.getenv("ITERDRAMA_HOME")
            or QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        )
        / "IterDrama"
    )
    base.mkdir(exist_ok=True, parents=True)
    lock = QLockFile(str(base / "workspace.lock"))
    if not lock.tryLock(200):
        QMessageBox.information(None, "IterDrama", "此作品库已在另一个窗口中打开。")
        return 1
    w = Window(base)
    if "--self-test" in sys.argv:
        w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    if "--self-test" in sys.argv:
        from verify import check

        QTimer.singleShot(400, lambda: check(w, app))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
