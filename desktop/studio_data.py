"""Local project format. Only artwork and user content may be exported."""

from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import uuid
from datetime import datetime

from audio_drama.defaults import ROLE_DEFAULTS
from audio_drama.review_state import current_score, pin_legacy_review, review_key

ASSETS = Path(__file__).resolve().parent / "assets"
VOICES = {
    "zh_female_liuchangnv_uranus_bigtts": "流畅女声 · 旁白",
    "zh_female_xiaohe_uranus_bigtts": "小何 · 沉静",
    "zh_female_vv_uranus_bigtts": "声线 VV · 明亮",
    "zh_male_linjiananhai_uranus_bigtts": "林间男孩 · 清朗",
    "zh_male_baqiqingshu_uranus_bigtts": "霸气青叔 · 稳重",
    "zh_male_ruyayichen_uranus_bigtts": "儒雅逸辰 · 温和",
}
EMOTIONS = dict(
    neutral="平静",
    happy="开心",
    sad="悲伤",
    angry="生气",
    surprised="惊讶",
    fearful="害怕",
    disgusted="厌恶",
)
DEFAULTS = dict(
    tts_engine="breeze",
    breeze_url="http://127.0.0.1:7860",
    writer=ROLE_DEFAULTS["writer"]["model"],
    evaluator=ROLE_DEFAULTS["evaluator"]["model"],
    evaluator_route="codex",
    writer_url=ROLE_DEFAULTS["writer"]["base_url"],
    evaluator_url=ROLE_DEFAULTS["evaluator"]["base_url"],
)


def review_route(settings):
    """A pre-selector installation may already have a configured API, including localhost."""
    if "evaluator_route" in settings:
        return settings["evaluator_route"]
    return "api" if settings.get("evaluator_url") else DEFAULTS["evaluator_route"]


def desktop_settings(saved):
    cfg = {**DEFAULTS, **saved, "evaluator_route": review_route(saved)}
    if cfg["evaluator_route"] == "codex":
        cfg["evaluator"] = DEFAULTS["evaluator"]
    if "breeze_url" not in saved and saved.get("tts_engine") == "index_tts2":
        cfg["tts_engine"] = "breeze"
    return cfg


DIMS = dict(
    premise_adherence="题面符合",
    character_consistency="角色一致",
    dialogue_quality="对白质量",
    plot_structure="情节结构",
    logic_coherence="逻辑连贯",
    prose_quality="文辞质量",
    creativity="创造性",
)


def grade_labels(evaluation):
    from audio_drama.rubric import LABELS, PROFILE

    if not evaluation.get("dimensions") or evaluation.get("metric_profile") == PROFILE:
        return LABELS
    return {k: v for k, v in DIMS.items() if k in evaluation["dimensions"]}


def verdict(accepted, evaluation):
    if accepted:
        return "保留"
    outcome = evaluation.get("revision_review", {}).get("outcome")
    return {"hold": "待核", "technical": "未完成", "rescue": "暂存"}.get(outcome, "回滚")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def cached_clip(path):
    """Confirmation and actual rendering must agree on cache integrity."""
    try:
        meta = read(path.with_suffix(".json"))
        return meta.get("status") == "已完成" and hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == meta.get("sha256")
    except (AttributeError, ValueError, OSError):
        return False


def person(name):
    return dict(
        name=name,
        aliases=[],
        gender="unknown",
        age_band="adult",
        personality="",
        occupation_or_role="",
    )


def segment(text="", speaker="narrator"):
    return dict(
        text=text,
        speaker=speaker,
        segment_id="s" + uuid.uuid4().hex[:12],
        type="narration" if speaker == "narrator" else "dialogue",
    )


def display(name):
    return "旁白" if name == "narrator" else name


def size(story):
    return sum(len(r["text"]) for r in story["segments"])


def bounds(project):
    target = project["target"]
    return project.get("low", round(target * 0.9)), project.get(
        "high", round(target * 1.1)
    )


def new_project(title):
    return dict(
        title=title,
        premise="",
        cast="",
        requirements="",
        target=1000,
        limit=5,
        auto_review=True,
        active_revision=True,
        whole_revision=True,
        threshold=4.0,
        genre="自定义",
        history=[],
        plan=[],
        arc={},
        voices={},
        local_voices={},
        audio={},
        status="草稿",
        story=dict(title=title, characters=[], segments=[], story_core={}),
    )


def snapshot(p, label, evaluation=None, accepted=True, reason="", story=None):
    item = dict(
        label=label,
        story=copy.deepcopy(story if story is not None else p["story"]),
        evaluation=evaluation or {},
        accepted=accepted,
        decision=reason,
    )
    if evaluation:
        item["review_key"] = review_key(p)
    p["history"].append(item)
    return item


def assign(story):
    from emotion_arc.voice_binder_v2 import character_to_target_vector, match_speaker
    from types import SimpleNamespace

    catalog = read(ASSETS / "voices.json")
    result = {"narrator": next(iter(VOICES))}
    for c in story["characters"]:
        target = character_to_target_vector(SimpleNamespace(**c), catalog)
        pool = {k: v for k, v in catalog.items() if k not in result.values()} or catalog
        _, log = match_speaker(target, pool, set(), return_log=True)
        result[c["name"]] = log["top1"]
    return result


def clear_media(p):
    p.pop("speech_seeds",None)
    p.update(audio={}, arc={}, plan={})


def fill_legacy_ids(story):
    """Use the same deterministic numbering for the current text and its snapshots."""
    if not isinstance(story.get("segments"), list):
        raise ValueError("历史稿缺少正文片段")
    rows = story["segments"]
    if any(not isinstance(r, dict) for r in rows):
        raise ValueError("剧本片段必须是对象")
    reserved = {r["segment_id"] for r in rows if isinstance(r.get("segment_id"), str)}
    serial = 1
    for row in rows:
        if not row.get("segment_id"):
            while f"s{serial:04d}" in reserved:
                serial += 1
            row["segment_id"] = f"s{serial:04d}"
            serial += 1


def imported(path):
    path = Path(path)
    stale = False
    if path.suffix.lower() == ".txt":
        p = new_project(path.stem)
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            m = re.match(r"^([^：:]{1,15})[：:]\s*(.+)$", line.strip())
            who = m[1].strip() if m else "narrator"
            if who == "旁白":
                who = "narrator"
            if who != "narrator" and not any(
                c["name"] == who for c in p["story"]["characters"]
            ):
                p["story"]["characters"].append(person(who))
            p["story"]["segments"].append(segment(m[2] if m else line.strip(), who))
    else:
        obj = read(path)
        if not isinstance(obj, dict) or not isinstance(obj.get("story", obj), dict):
            raise ValueError("请选择剧本 JSON 或完整的工作台工程")
        story = obj.get("story", obj)
        if (not isinstance(story.get("title"), str)
                or not isinstance(story.get("characters"), list)
                or not isinstance(story.get("segments"), list)
                or any(not isinstance(row, dict) for row in story["segments"])):
            raise ValueError("导入的剧本需要标题、角色表和正文片段")
        stale = "设定已变更" in str(obj.get("status", ""))
        if "word_count" in story and (type(story["word_count"]) is not int or story["word_count"] < 0):
            raise ValueError("剧本 word_count 须为非负整数")
        fill_legacy_ids(story)
        if not story["characters"] and all(r.get("speaker") == "narrator" for r in story["segments"]):
            story["characters"] = [person("朗读者")]
        p = new_project(story["title"])
        p["story"] = story
        if type(story.get("word_count")) is int and 50 <= story["word_count"] <= 10000:
            p["target"] = story["word_count"]
        if "history" in obj:
            p.update(
                {k: obj[k] for k in p if k in obj and k not in ("audio", "status")}
            )
            if (type(p["target"]) is not int or p["target"] <= 0
                    or type(p["threshold"]) not in (int, float) or not 0 <= p["threshold"] <= 5
                    or type(p["limit"]) is not int or p["limit"] < 1):
                raise ValueError("请检查导入工程的目标篇幅、评分门槛与轮数")
            for field in ("auto_review", "active_revision", "whole_revision"):
                if type(p[field]) is not bool:
                    raise ValueError(f"工程设置 {field} 必须是布尔值")
            if not isinstance(p["history"], list):
                raise ValueError("导入工程的历史版本格式不正确")
            # Optional keys are absent from new_project. Preserve explicit limits until
            # the user changes the target, rather than silently using the default ±10%.
            if "low" in obj or "high" in obj:
                lo, hi = bounds(dict(p, **{k: obj[k] for k in ("low", "high") if k in obj}))
                if type(lo) is not int or type(hi) is not int or not 0 < lo <= hi:
                    raise ValueError("导入工程的篇幅上下限须为正整数，且下限不能高于上限")
                p.update(low=lo, high=hi)
            if isinstance(obj.get("stop"), str):
                p["stop"] = obj["stop"]
            if isinstance(obj.get("models"), dict):
                p["models"] = {k: obj["models"][k] for k in ("writer", "evaluator")
                               if isinstance(obj["models"].get(k), str)}
        elif "evaluation" in obj:
            imported_row = snapshot(p, "导入评审", obj["evaluation"], reason=obj.get("decision", ""))
            if stale:
                imported_row["review_key"] = "legacy-stale"
        elif path.name == "final.json":
            for f in sorted(path.parent.glob("round-*.json")):
                r = read(f)
                snapshot(
                    p,
                    "第 %d 轮" % r["n"],
                    r["evaluation"],
                    r["accepted"],
                    r["decision"],
                    r["story"],
                )
    bindings = p.get("local_voices", {})
    if not isinstance(bindings, dict) or any(
        not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{32}", v)
        for v in bindings.values()
    ):
        raise ValueError("项目中的本地音色绑定无效")
    story = p["story"]
    if not story["segments"]:
        raise ValueError("剧本没有正文")
    if not story["characters"] and all(
        r.get("speaker") == "narrator" for r in story["segments"]
    ):
        story["characters"] = [person("朗读者")]
    validate(story)
    if p["history"]:
        for item in p["history"]:
            if (not isinstance(item, dict) or not isinstance(item.get("story"), dict)
                    or type(item.get("accepted")) is not bool or not isinstance(item.get("label"), str)):
                raise ValueError("无效的历史版本")
            item.setdefault("decision", "")
            fill_legacy_ids(item["story"])
            validate(item["story"])
            e = item.get("evaluation")
            if not isinstance(e, dict):
                raise ValueError("无效的历史评审")
            for key in ("assessment", "fact_audit", "dimensions", "revision_review"):
                if key in e and not isinstance(e[key], dict):
                    raise ValueError(f"评审的 {key} 须为对象")
            for section, key in (("assessment", "decision_scores"), ("fact_audit", "release_decision")):
                if key in e.get(section, {}) and not isinstance(e[section][key], dict):
                    raise ValueError(f"评审的 {section}.{key} 须为对象")
    if not p["voices"]:
        p["voices"] = assign(story)
    if p["plan"]:
        from audio_drama.generator import _story_from_data
        from emotion_arc.performance_plan import validate_plan

        validate_plan(_story_from_data(story, p["target"]), p["voices"], p["plan"])
    if not p["history"]:
        snapshot(p, "导入原稿")
    if stale:
        p["status"] = "设定已变更"
        pin_legacy_review(p)
    if current_score(p) is None:
        p["status"] = "待评审"
    else:
        from audio_drama.review_state import text_ready
        p["status"] = "已达标" if text_ready(p) else "待审稿"
    return p


def validate(story):
    from audio_drama.generator import validate_story

    errors = validate_story(story)
    if errors:
        raise ValueError("请检查剧本：" + "、".join(errors[:3]))
    names = [c["name"] for c in story["characters"]]
    if len(set(names)) != len(names) or any(
        n in ("narrator", "旁白", "") for n in names
    ):
        raise ValueError("角色名须唯一，旁白为保留名称")


def tutorial_project():
    """Build a local practice copy from the documented input format, with no saved output."""
    from audio_drama.generator import _story_from_data
    from emotion_arc.performance_plan import build_performance_plan

    root = ASSETS if getattr(sys, "frozen", False) else ASSETS.parent.parent / "docs" / "examples"
    p = imported(root / "voice_check.json")
    p["tutorial"] = True
    p["plan"] = build_performance_plan(
        _story_from_data(p["story"], p["target"]), p["voices"], contextual=False
    )
    return p


def _library_project(data):
    """Old demo manifests may describe an optional recording absent from this install."""
    project = json.loads(data)
    name = project.get("audio", {}).get("file")
    if name in ("demo1.wav", "demo5.wav", "demo9.wav", "demo_receipt.wav"):
        if not (ASSETS / name).is_file():
            project.update(audio={}, status="示例 · 未附音频")
    return project


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(self.root / "library.sqlite")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS works (id TEXT PRIMARY KEY, edited TEXT, archived INTEGER DEFAULT 0, data TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, project TEXT, kind TEXT, state TEXT, message TEXT)"
        )
        self.db.execute("UPDATE jobs SET state='中断' WHERE state='运行中'")
        self.db.commit()

    def store(self, p, key=None):
        key = key or uuid.uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT INTO works(id,edited,data) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET edited=excluded.edited,data=excluded.data",
                (
                    key,
                    datetime.now().isoformat(timespec="microseconds"),
                    json.dumps(p, ensure_ascii=False),
                ),
            )
        return key

    def items(self, archived=False):
        return [
            (key, time[:16].replace("T", " "), _library_project(data))
            for key, time, data in self.db.execute(
                "SELECT id,edited,data FROM works WHERE archived=? ORDER BY edited DESC",
                (archived,),
            )
        ]

    def load(self, key):
        return _library_project(
            self.db.execute("SELECT data FROM works WHERE id=?", (key,)).fetchone()[0]
        )

    def job(self, key, project, kind, state, message=""):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?)",
                (key, project, kind, state, message),
            )

    def archive(self, key, flag):
        with self.db:
            self.db.execute("UPDATE works SET archived=? WHERE id=?", (flag, key))

    def erase(self, key):
        with self.db:
            self.db.execute("DELETE FROM works WHERE id=?", (key,))

    def tutorial(self):
        """Reopen an unchanged exercise. Never overwrite an edited or archived work."""
        sample = tutorial_project()
        for key, _, project in self.items():
            if project.get("tutorial") and project["story"] == sample["story"]:
                return key
        return self.store(sample)

    def demos(self):
        if self.db.execute("PRAGMA user_version").fetchone()[0]:
            return
        self.tutorial()
        self.db.execute("PRAGMA user_version=1")
        self.db.commit()


def media_file(project, folder):
    name = project["audio"].get("file", "")
    if not name or Path(name).name != name:
        return None
    f = (ASSETS if name.startswith("demo") else folder) / name
    return f if f.is_file() else None
