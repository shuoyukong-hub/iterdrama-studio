from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QDialog,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QPlainTextEdit,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QDialogButtonBox,
    QMessageBox,
    QFileDialog,
)
from studio_data import VOICES, EMOTIONS, display
from services import credential


def button(title, slot, style=""):
    b = QPushButton(title)
    b.setCursor(Qt.PointingHandCursor)
    b.setObjectName(style)
    b.clicked.connect(lambda checked=False: slot())
    return b


def label(text, style=""):
    w = QLabel(str(text))
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(style)
    w.setWordWrap(True)
    return w


def combo(values, value=None):
    w = QComboBox()
    for k, v in values.items():
        w.addItem(v, k)
    w.setCurrentIndex(max(0, w.findData(value)))
    return w


def ask(parent, title, content):
    return (
        QMessageBox.question(parent, title, content, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        == QMessageBox.Yes
    )


class Form(QDialog):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(490)
        self.main = QVBoxLayout(self)
        self.main.setContentsMargins(24, 20, 24, 20)
        self.main.setSpacing(12)
        self.main.addWidget(label(title, "h2"))
        self.form = QFormLayout()
        self.form.setSpacing(10)
        self.main.addLayout(self.form)
        self.fields = {}

    def add(self, k, title, value="", options=None, area=0, span=None):
        if options:
            w = combo(options, value)
        elif span:
            w = QDoubleSpinBox() if isinstance(value, float) else QSpinBox()
            w.setRange(*span)
            if isinstance(value, float):
                w.setSingleStep(0.05)
            w.setValue(value)
        elif area:
            w = QPlainTextEdit(value)
            w.setFixedHeight(area)
        else:
            w = QLineEdit(value)
        self.fields[k] = w
        self.form.addRow(title, w)
        return w

    def finish(self, confirm="确定"):
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText(confirm)
        box.button(QDialogButtonBox.Ok).setObjectName("accent")
        box.button(QDialogButtonBox.Cancel).setText("取消")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.main.addWidget(box)

    def values(self):
        result = {}
        for k, w in self.fields.items():
            if isinstance(w, QComboBox):
                v = w.currentData()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                v = w.value()
            elif isinstance(w, QPlainTextEdit):
                v = w.toPlainText().strip()
            else:
                v = w.text().strip()
            result[k] = v
        return result


def brief(owner, p, new):
    f = Form(owner, "新建有声剧" if new else "创作设定")
    f.add("title", "作品名", p["title"]).setPlaceholderText("留空由模型拟题")
    f.add("genre", "类型", p["genre"], {v: v for v in ["自定义", "悬疑", "情感", "校园", "科幻", "日常"]})
    f.add("premise", "故事创意", p["premise"], area=84).setPlaceholderText(
        "谁在什么地方遇到了怎样的难题？"
    )
    f.add("cast", "角色设定", p["cast"], area=68).setPlaceholderText("姓名、年龄、身份、性格和人物关系")
    f.add("requirements", "验收要求", p["requirements"], area=74).setPlaceholderText(
        "每行一条，写清事件顺序和必须满足的条件"
    )
    f.add("target", "目标字符数", p["target"], span=(50, 10000))
    f.add("threshold", "评分门槛", float(p["threshold"]), span=(0, 5))
    f.add("limit", "最多轮数", p["limit"], span=(1, 10))
    f.main.addWidget(label("默认检查目标篇幅的 ±10%，含标点，不含说话人。", "muted"))
    f.finish("创建作品" if new else "保存")
    if f.exec():
        v = f.values()
        v["title"] = v["title"] or "未命名作品"
        return v


def character(owner, c, voice, local_mode=False):
    f = Form(owner, "角色画像与音色")
    if c:
        f.add("name", "角色名", c["name"])
        f.add("gender", "性别", c["gender"], dict(unknown="未指定", male="男", female="女"))
        f.add(
            "age_band",
            "年龄段",
            c["age_band"],
            dict(
                unknown="未指定",
                child="儿童",
                teen="少年",
                young_adult="青年",
                adult="成年",
                middle_aged="中年",
                elderly="老年",
            ),
        )
        f.add("occupation_or_role", "身份", c["occupation_or_role"])
        f.add("personality", "性格与语言习惯", c["personality"], area=84)
    if not local_mode:
        f.add("voice", "豆包音色", voice, VOICES)
    f.finish("保存角色")
    if f.exec():
        return f.values()


def acting(owner, row):
    f = Form(owner, "调整本句演绎")
    f.form.addRow(display(row["speaker"]), label(row["text"][:135]))
    if row["speaker"] != "narrator":
        f.add("emotion", "情绪", row["emotion"], EMOTIONS)
        f.add("speed", "相对语速", float(row["speed"]), span=(0.9, 1.1))
        f.add("delivery", "演绎提示", row.get("delivery", ""), area=84)
    f.add("pause_after_s", "句后停顿（秒）", float(row["pause_after_s"]), span=(0, 2))
    f.form.addRow("导演依据", label(row.get("reason", "手动调整")))
    f.finish("应用到本句")
    if f.exec():
        return f.values()


def settings(owner, cfg):
    f = Form(owner, "模型与本地设置")
    for role, title in [("writer", "写作及导演"), ("evaluator", "剧本评审"), ("doubao", "豆包语音")]:
        if role != "doubao":
            f.add(role, title, cfg[role])
            f.add(role + "_url", "接口地址", cfg[role + "_url"])
        w = f.add(role + "_key", title + "密钥")
        w.setEchoMode(QLineEdit.Password)
        exists = credential(role, cfg.get(role + "_url", ""))
        w.setPlaceholderText("已保存，留空沿用" if exists else "粘贴 API Key")
    folder = f.add("destination", "导出目录", cfg.get("destination", ""))

    def change():
        path = QFileDialog.getExistingDirectory(f, "选择默认导出目录")
        if path:
            folder.setText(path)

    f.form.addRow("", button("选择目录", change))
    f.main.addWidget(
        label("密钥按接口地址保存在本机 Windows 凭据管理器。输入 - 可移除对应密钥。", "muted")
    )
    for role, name in [
        ("writer", "测试写作"),
        ("evaluator", "测试评审"),
        ("doubao", "测试豆包（合成两字）"),
    ]:
        f.form.addRow(
            "",
            button("保存并" + name, lambda r=role: f.done({"writer": 2, "evaluator": 3, "doubao": 4}[r])),
        )
    f.finish("保存")
    result = f.exec()
    if result:
        from urllib.parse import urlsplit

        data = f.values()
        for r in ["writer", "evaluator"]:
            u = urlsplit(data[r + "_url"])
            if u.scheme != "https" or not u.hostname or u.username or u.query or not data[r]:
                raise ValueError("请填写模型名称和不含凭据的 HTTPS 接口地址")
        for role in ("writer", "evaluator", "doubao"):
            value = data.pop(role + "_key")
            if value:
                credential(role, data.get(role + "_url", ""), "" if value == "-" else value)
        return data, {2: "writer", 3: "evaluator", 4: "doubao"}.get(result)


class Curve(QWidget):
    def __init__(self, arc):
        super().__init__()
        self.points = arc.get("arc", [])
        self.setMinimumHeight(88)
        self.setToolTip("横轴为全剧进度，纵轴为情绪强度 0–1")

    def paintEvent(self, e):
        w = self.width() - 20
        a = QPainter(self)
        a.setRenderHint(QPainter.Antialiasing)
        a.setPen(QColor("#dfe4ec"))
        for y in (12, 42, 72):
            a.drawLine(10, y, w + 10, y)
        path = QPainterPath()
        for i, pt in enumerate(self.points):
            x = 10 + pt["position_pct"] * w
            y = 72 - 60 * pt["intensity"]
            (path.lineTo if i else path.moveTo)(x, y)
        a.setPen(QPen(QColor("#5548d8"), 2.5))
        a.drawPath(path)
        a.end()
