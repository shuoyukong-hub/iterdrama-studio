"""Reference recordings and local inference. Only local settings can select executable code."""

import ctypes
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np
import soundfile as sf
from studio_data import ASSETS, digest, read, save

ENGINES = {
    "breeze": "本地 Breeze TTS 2 · 角色配音",
    "doubao": "豆包在线合成",
    "qwen_base": "本地 Qwen3-TTS Base",
    "index_tts2": "本地 IndexTTS2 · 情绪克隆",
    "custom": "本地自定义适配器",
}


def local(cfg):
    return cfg.get("tts_engine", "doubao") in ("breeze", "qwen_base", "custom", "index_tts2")


class VoiceBank:
    def __init__(self, root):
        self.root = Path(root) / "references"

    def entries(self):
        path = self.root / "voices.json"
        return read(path) if path.exists() else {}

    def add(self, path, name, transcript, *, age_band="unknown", gender="unknown", designed=False):
        from emotion_arc.breeze_cast import tags
        meta = tags(age_band, gender)
        name = name.strip()
        if not name:
            raise ValueError("请填写音色名称")
        entries = self.entries()
        if any(e["name"] == name for e in entries.values()):
            raise ValueError("已有同名参考音色")
        info = sf.info(path)
        if not 0 < info.duration <= 300:
            raise ValueError("请选取 5 分钟以内的参考录音")
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
            raise ValueError("参考录音为空或静音")
        key = uuid.uuid4().hex
        self.root.mkdir(parents=True, exist_ok=True)
        dest = self.root / (key + ".wav")
        sf.write(dest, samples, rate, subtype="PCM_24")
        try:
            entries[key] = dict(
                name=name, transcript=transcript.strip(), seconds=len(samples) / rate,
                **meta, designed=bool(designed)
            )
            save(self.root / "voices.json", entries)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        return key

    def path(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
            raise ValueError("参考音色编号无效")
        return self.root / (key + ".wav")

    def edit(self, key, name, transcript, *, age_band=None, gender=None):
        from emotion_arc.breeze_cast import tags
        entries = self.entries()
        name = name.strip()
        if key not in entries:
            raise ValueError("参考音色已移除")
        if not name or any(k != key and e["name"] == name for k, e in entries.items()):
            raise ValueError("请填写不重复的音色名称")
        old = entries[key]
        meta = tags(age_band or old.get("age_band", "unknown"), gender or old.get("gender", "unknown"))
        entries[key].update(name=name, transcript=transcript.strip(), **meta)
        save(self.root / "voices.json", entries)

    def remove(self, key):
        entries = self.entries()
        if key in entries:
            del entries[key]
            save(self.root / "voices.json", entries)
            self.path(key).unlink(missing_ok=True)


def validate_settings(cfg):
    if cfg.get("tts_engine", "doubao") not in ENGINES:
        raise ValueError("语音后端无效")
    if not local(cfg):
        return
    if cfg["tts_engine"] == "breeze":
        from dialogue.breeze import LOCAL_URL, local_url
        local_url(cfg.get("breeze_url", LOCAL_URL))
        return
    for k, caption, kind in [
        ("tts_python", "Python 解释器", "file"),
        ("tts_model_dir", "模型目录", "dir"),
    ]:
        val = cfg.get(k, "")
        if not val or not (
            Path(val).is_file() if kind == "file" else Path(val).is_dir()
        ):
            raise ValueError("请选择存在的" + caption)
    if cfg["tts_engine"] == "custom":
        adapter = Path(cfg.get("tts_adapter", ""))
        if not adapter.is_file() or adapter.suffix.lower() != ".py":
            raise ValueError("请选择本地 Python 适配器文件")
    elif cfg["tts_engine"] == "index_tts2":
        directory = Path(cfg["tts_model_dir"])
        if (
            not (directory / "config.yaml").is_file()
            or not (directory.parent / "indextts/infer_v2.py").is_file()
        ):
            raise ValueError("请选择 IndexTTS2 源码目录下的 checkpoints 文件夹")
    else:
        f = Path(cfg["tts_model_dir"]) / "config.json"
        if not f.is_file() or read(f).get("tts_model_type") != "base":
            raise ValueError(
                "请选择 Qwen3-TTS Base 克隆模型的目录，目录内需有 config.json"
            )


class LocalRequests:
    def __init__(self, cfg, root, bindings):
        validate_settings(cfg)
        self.cfg = cfg
        self.bank = VoiceBank(root)
        self.voices = self.bank.entries()
        self.bindings = bindings
        self.references = {}
        if cfg["tts_engine"] == "breeze":
            from dialogue.breeze import Breeze, LOCAL_URL
            self.endpoint = cfg.get("breeze_url", LOCAL_URL)
            with Breeze(self.bank.root.parent / ".breeze-cache", self.endpoint) as client:
                self.model = client.model
            return
        directory = Path(cfg["tts_model_dir"]).resolve()
        files = []
        for f in sorted(directory.rglob("*")):
            if f.is_file() and not any(
                x.startswith(".") for x in f.relative_to(directory).parts
            ):
                stat = f.stat()
                files.append(
                    (str(f.relative_to(directory)), stat.st_size, stat.st_mtime_ns)
                )
        adapter_hash = (
            hashlib.sha256(Path(cfg["tts_adapter"]).read_bytes()).hexdigest()
            if cfg["tts_engine"] == "custom"
            else ""
        )
        if cfg["tts_engine"] == "index_tts2":
            adapter_hash = digest(
                [
                    hashlib.sha256((ASSETS / f).read_bytes()).hexdigest()
                    for f in ("index_backend.py", "clone_runner.py")
                ]
            )
        self.model = digest([str(directory), files, cfg["tts_python"], adapter_hash])

    def bind_replays(self, project, folder, preview=-1):
        """Only a playback of the same earlier recording can follow its selected take."""
        from voice_quality import original_request

        self.replays = {}
        self.recordings = {}
        self.clip_dir = folder / "cache"
        prior = {}
        for i, item in enumerate(project["plan"]):
            scene = item["voice_scene"]
            if scene["channel"] == "record":
                prior[scene["segment_id"]] = i
            if (preview >= 0 and i != preview) or scene["channel"] != "playback" or not item.get("replay_of"):
                continue
            if item["replay_of"] not in prior:
                raise ValueError(f"第 {i + 1} 段找不到对应的前文录音，请重新规划演绎")
            index = prior[item["replay_of"]]
            source = (original_request(project, self, index) if review_enabled(self.cfg)
                      else self.make(project["plan"][index]))
            replay = self.make(item)
            if any(source[k] != replay[k] for k in ("text","speaker","voice","reference_sha256")):
                raise ValueError(f"第 {i + 1} 段与第 {index + 1} 段的角色、参考音或台词不同，请核对回放")
            self.replays[digest(replay)] = (digest(source), index + 1)
            self.recordings[digest(source)] = source

    def make(self, row):
        speaker = row["speaker"]
        key = self.bindings.get(speaker)
        if key not in self.voices:
            raise ValueError(
                "请在角色画像中为"
                + ("旁白" if speaker == "narrator" else speaker)
                + "选择并保存参考音色"
            )
        path = self.bank.path(key)
        if key not in self.references:
            if not path.is_file():
                raise ValueError("语音库缺少录音：" + self.voices[key]["name"])
            self.references[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        performance = {
            k: row[k]
            for k in (
                "emotion",
                "intensity",
                "speed",
                "delivery",
                "intention",
                "emphasis",
                "pauses",
                "action",
            )
            if k in row
        }
        if self.cfg["tts_engine"] == "breeze":
            if not self.voices[key]["transcript"].strip():
                raise ValueError("请先在语音库为 " + self.voices[key]["name"] + " 填写参考录音的准确文字稿")
            performance.update(action_offset=row.get("action_offset", 0))
            if row.get("specific_tone"):
                performance["specific_tone"] = True
            if row.get("voice_scene"):
                performance["voice_scene"] = row["voice_scene"]
        if self.cfg["tts_engine"] == "qwen_base":
            performance = {}
        elif self.cfg["tts_engine"] == "index_tts2":
            performance = {k: row[k] for k in ("emotion", "intensity") if k in row}
        request = dict(
            version=1,
            backend=self.cfg["tts_engine"],
            model=self.model,
            text=row["text"],
            voice=key,
            reference_sha256=self.references[key],
            reference_text=self.voices[key]["transcript"],
            performance=performance,
        )

        if self.cfg["tts_engine"] == "index_tts2":
            if self.cfg.get("quality_enabled") or "seed" in row:
                # Only trusted local batch code can set an explicit seed.
                seed = row.get("seed", int(digest(request)[:8], 16))
                if type(seed) is not int or not 0 <= seed < 2**32:
                    raise ValueError("无效的语音随机种子")
                request["seed"] = seed
        if self.cfg["tts_engine"] == "breeze":
            seed = row.get("seed", int(digest(request)[:8], 16))
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("无效的 Breeze 随机种子")
            if row.get("manual_acting"):
                performance["manual_acting"] = True
            if row.get("reason") == "保守基线":
                performance["reason"] = "保守基线"
            request.update(version=4, speaker=speaker, cfg=2.0, seed=seed % 2**31)
            base = digest(request)
            recording = getattr(self, "replays", {}).get(base)
            if recording:
                source, index = recording
                request.update(replay=dict(base=base, source=source, source_index=index, version=2))
        return request

    def _breeze(self, requests, on_clip, progress):
        from dialogue.breeze import Breeze, load_reference
        import run_receipts
        from emotion_arc.breeze_direction import phrases
        from dialogue.breeze_breath import smooth_breaths
        from scipy.signal import resample_poly

        # The desktop owns the clip cache and redo decision. Never reuse
        # server takes behind its back, or relabel audio after a model switch.
        refs = {}
        with TemporaryDirectory(prefix="iterdrama-breeze-") as tmp, Breeze(tmp, self.endpoint) as client:
            client.on_wait = progress
            for i, req in enumerate(requests):
                if req["model"] != client.model:
                    raise RuntimeError("Breeze 模型已切换，请重新合成")
                key = req["voice"]
                if key not in refs:
                    path = self.bank.path(key)
                    if hashlib.sha256(path.read_bytes()).hexdigest() != req["reference_sha256"]:
                        raise ValueError("Breeze 参考录音已变更，请重新执行")
                    refs[key] = load_reference(path, req["reference_text"])
                link = req.get("replay")
                if link and link["base"] == digest({k:v for k,v in req.items() if k != "replay"}):
                    from voice_quality import clip, synthesize
                    from emotion_arc.voice_scene import apply_channel

                    # Direct API clients may ask for a playback first. Always commit
                    # the exact source WAV so the later master uses the same read.
                    original = self.recordings.get(link["source"])
                    if not original:
                        raise ValueError("回放所用的原始录音已变更，请重新合成")
                    folder = self.clip_dir.parent
                    synthesize(self, [(folder, original)], progress)
                    samples = clip(folder, link["source"])
                    progress(f"Breeze TTS 2 复用录音 · {self.voices[key]['name']}")
                    run_receipts.write("replay", source=link["source"], target=digest(req))
                    on_clip(i, apply_channel(samples, req["performance"]["voice_scene"], 32000))
                    continue
                row = dict(speaker=req["speaker"], text=req["text"], pause_after_s=0.,
                           speed=1., emotion="neutral", intensity=.3)
                row.update(req["performance"])
                parts = phrases(row)
                chunks = []
                previous_tail = 0
                progress(f"Breeze TTS 2 配音 {i+1}/{len(requests)} · {self.voices[key]['name']}")
                for j, p in enumerate(parts):
                    audio, receipt = client.speak(p["spoken"], p["instruction"], ref=refs[key],
                                                  seed=req["seed"], cfg=req["cfg"], resume=False)
                    run_receipts.speech(receipt)
                    if row.get("reason") != "保守基线":
                        audio, reductions = smooth_breaths(audio, row)
                        if reductions:
                            progress(f"已轻压 {len(reductions)} 处换气或尾部短响 · {self.voices[key]['name']}")
                    if row.get("voice_scene"):
                        from emotion_arc.voice_scene import apply_channel
                        audio = apply_channel(audio, row["voice_scene"])
                    if len(parts) > 1:
                        from dialogue.breeze_mix import edges
                        audio, head, tail = edges(audio)
                        if j:
                            target = round(24000*parts[j-1]["pause"])
                            gap = max(0, target-previous_tail-head)
                            chunks.append(np.zeros(gap, dtype=np.float32))
                        previous_tail = tail
                    chunks.append(audio)
                samples = resample_poly(np.concatenate(chunks), 4, 3)
                on_clip(i, samples)

    def infer(self, requests, on_clip, progress):
        """Load the model once, publish each completed clip, stop descendants on cancellation."""

        if self.cfg["tts_engine"] == "breeze":
            return self._breeze(requests, on_clip, progress)
        with TemporaryDirectory(prefix="iterdrama-clone-") as tmp:
            items = [
                dict(req, reference_audio=str(self.bank.path(req["voice"]).resolve()))
                for req in requests
            ]
            payload = dict(
                engine=self.cfg["tts_engine"],
                model_dir=self.cfg["tts_model_dir"],
                adapter=self.cfg.get("tts_adapter", ""),
                items=items,
                temporary=tmp,
            )
            with model_process(
                self.cfg["tts_python"],
                self.bank.root.parent,
                "clone_runner.py",
                payload,
            ) as proc:
                for i, req in enumerate(requests):
                    path = Path(tmp) / f"{i}.wav"
                    progress(
                        f"本地克隆 {i + 1}/{len(requests)}　"
                        + self.voices[req["voice"]]["name"]
                    )
                    wait_file(proc, path)
                    samples, rate = sf.read(path, dtype="float32")
                    if rate != 32000:
                        from scipy.signal import resample_poly

                        g = math.gcd(rate, 32000)
                        samples = resample_poly(samples, 32000 // g, rate // g)
                    on_clip(i, samples)


@contextmanager
def model_process(executable, home, runner, payload):
    """Parent cancellation kills only this job and its descendants."""
    import win32api, win32con, win32job

    python = Path(executable).resolve()
    tmp = payload["temporary"]
    prefix = python.parent
    env = os.environ.copy()
    for k in list(env):
        if (
            k.startswith(("_PYI_", "ITERDRAMA_", "DOUBAO_"))
            or k.endswith(("_API_KEY", "_TOKEN"))
            or k
            in (
                "PYTHONHOME",
                "PYTHONPATH",
                "DOUBAO_API_KEY",
            )
        ):
            env.pop(k, None)
    paths = [prefix, prefix / "Library/bin", prefix / "Scripts"]
    env.update(
        PATH=os.pathsep.join(map(str, paths)) + os.pathsep + env.get("PATH", ""),
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.setdefault(
        "NUMBA_CACHE_DIR",
        str(home / "runtime-cache" / "numba"),
    )
    handle = win32job.CreateJobObject(None, "")
    limit = win32job.QueryInformationJobObject(
        handle, win32job.JobObjectExtendedLimitInformation
    )
    limit["BasicLimitInformation"]["LimitFlags"] |= (
        win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    win32job.SetInformationJobObject(
        handle, win32job.JobObjectExtendedLimitInformation, limit
    )
    proc = None
    try:
        if getattr(sys, "frozen", False):
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            proc = subprocess.Popen(
                [str(python), str(ASSETS / runner)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=tmp,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        finally:
            if getattr(sys, "frozen", False):
                ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
        child = win32api.OpenProcess(
            win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,
            False,
            proc.pid,
        )
        try:
            win32job.AssignProcessToJobObject(handle, child)
        finally:
            child.Close()
        proc.stdin.write(json.dumps(payload, ensure_ascii=False).encode("utf8") + b"\n")
        proc.stdin.close()
        yield proc
        if proc.wait(timeout=120) != 0:
            raise RuntimeError("本地模型进程异常退出")
    finally:
        handle.Close()
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def wait_file(proc, path):
    deadline = time.monotonic() + 1200
    while not path.is_file():
        if proc.poll() is not None and not path.is_file():
            error = path.parent / "error.txt"
            detail = (
                error.read_text("utf8")
                if error.is_file()
                else f"进程退出 {proc.returncode}，请检查模型环境"
            )
            raise RuntimeError("本地推理失败 · " + detail)
        if time.monotonic() > deadline:
            raise RuntimeError("本地模型单段等待超过 20 分钟，已完成片段可以续用")
        time.sleep(0.12)


def review_enabled(cfg):
    return cfg.get("tts_engine") in ("index_tts2", "breeze") and cfg.get("quality_enabled") is True


def validate_review(cfg):
    if not review_enabled(cfg):
        return
    exe = Path(cfg.get("asr_python", ""))
    root = Path(cfg.get("asr_model_dir", ""))
    if not exe.is_file():
        raise ValueError("请选择已安装 FunASR 的 Python 解释器，或关闭配音质检")
    if not all(
        (root / name).is_file() for name in ("model.pt", "config.yaml", "tokens.json")
    ):
        raise ValueError("请选择完整的 SenseVoiceSmall 模型目录，或关闭配音质检")
    if cfg.get("quality_rounds", 2) not in (1, 2):
        raise ValueError("配音质检最多两轮")


def transcribe(cfg, home, paths, on_result, progress):
    validate_review(cfg)
    if not paths:
        return
    with TemporaryDirectory(prefix="iterdrama-asr-") as tmp:
        data = dict(
            temporary=tmp,
            model_dir=str(Path(cfg["asr_model_dir"]).resolve()),
            items=[str(p.resolve()) for p in paths],
        )
        with model_process(
            cfg["asr_python"], home, "recognize_runner.py", data
        ) as proc:
            for i in range(len(paths)):
                path = Path(tmp) / f"{i}.json"
                progress(f"本地转写核对 {i + 1}/{len(paths)}")
                wait_file(proc, path)
                on_result(i, read(path))
