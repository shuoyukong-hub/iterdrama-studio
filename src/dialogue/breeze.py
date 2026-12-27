"""Local Breeze TTS 2. One request at a time, PCM in, verified WAV out."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

RATE = 24_000
LOCAL_URL = "http://127.0.0.1:7860"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_write(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent, suffix=".part") as stream:
        name = Path(stream.name)
        stream.write(data)
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def write_json(path, obj):
    atomic_write(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def wav_bytes(x):
    buf = io.BytesIO()
    sf.write(buf, x, RATE, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def decode(data):
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    check(x, sr)
    return x


def check(x, sr=RATE):
    if sr != RATE or x.ndim != 1 or len(x) < 0.08 * RATE or not np.isfinite(x).all():
        raise ValueError("需要完整的 24 kHz 单声道音频")
    if np.max(np.abs(x)) < .001 or np.std(x) < 1e-5:
        raise ValueError("无有效语音，请换种子或核对文本")


@dataclass(frozen=True)
class Reference:
    data: bytes
    text: str

    @classmethod
    def load(cls, path, text):
        data = Path(path).read_bytes()
        decode(data)
        if not text.strip():
            raise ValueError("参考录音必须附准确文字稿")
        return cls(data, text.strip())


def load_reference(path, text):
    """Normalize desktop/library recordings to the mono PCM rate expected by Breeze."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Breeze 参考音色须填写与录音一致的文字稿")
    data = Path(path).read_bytes()
    if sf.info(io.BytesIO(data)).format != "WAV":
        raise ValueError("Breeze 参考录音需要 WAV 格式")
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if sr == RATE and x.shape[1] == 1:
        check(x[:, 0])
        return Reference(data, text.strip())
    from scipy.signal import resample_poly
    ratio = math.gcd(sr, RATE)
    x = resample_poly(x.mean(axis=1), RATE//ratio, sr//ratio)
    check(x)
    return Reference(wav_bytes(x), text.strip())


def local_url(base_url=LOCAL_URL):
    try:
        url = httpx.URL(base_url)
    except (TypeError, httpx.InvalidURL) as exc:
        raise ValueError("无效的 Breeze 服务地址") from exc
    if (url.scheme != "http" or url.host not in ("localhost", "127.0.0.1", "::1")
            or url.path != "/" or url.userinfo or url.query or url.fragment):
        raise ValueError("Breeze 仅使用本机 HTTP 地址，例如 http://127.0.0.1:7860")
    return url


class Breeze:
    # The local service accepts a single inference. Keep retries bounded and cancellable
    # by the workbench, without retrying a rejected input or exposing the server body.
    BUSY_DELAYS = (2, 4, 8, 12, 16, 20, 24)

    def __init__(self, cache, base_url=LOCAL_URL, *, transport=None):
        self.on_wait = None
        self.cache = Path(cache)
        url = local_url(base_url)
        self.client = httpx.Client(base_url=url, trust_env=False,
                                   timeout=httpx.Timeout(180, connect=5), transport=transport)
        try:
            h = self.client.get("/health").raise_for_status().json()
            if h.get("status") != "ok" or h.get("sample_rate") != RATE:
                raise RuntimeError(f"语音服务尚未就绪或采样率不匹配：{h}")
            m = self.client.get("/v1/model").raise_for_status().json()
            self.model = m["model_digest"]
            self.limit_s = float(m["max_new_tokens"]) / float(m["frame_rate"])
        except httpx.HTTPError as exc:
            self.client.close()
            raise RuntimeError(f"无法连接 Breeze TTS 2（{url}），请先启动本机服务并检查端口") from exc
        except Exception:
            self.client.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    def speak(self, text, instruction, *, seed, cfg=4., ref=None, resume=True):
        """Render one take. No retries on invalid input or empty audio."""
        if not text.strip() or not math.isfinite(cfg) or cfg <= 0 or not 0 <= seed < 2**31:
            raise ValueError("无效的文字、CFG 或种子")
        form = dict(text=text, instruction=instruction, cfg_scale=str(float(cfg)), seed=str(seed))
        files = None
        if ref is not None:
            form["ref_text"] = ref.text
            files = {"ref_audio": ("reference.wav", ref.data, "audio/wav")}
        request = {
            "model": self.model, "rate": RATE, "version": 1,
            "reference_hash": digest(ref.data) if ref else None, **form,
        }
        key = digest(canonical(request))
        wav = self.cache / (key + ".wav")
        receipt = self.cache / (key + ".json")
        if resume and wav.is_file() and receipt.is_file():
            try:
                data = wav.read_bytes()
                record = read_json(receipt)
                if record["request"] == request and record["wav_hash"] == digest(data):
                    return decode(data), {**record, "cached": True}
            except (OSError, KeyError, ValueError, RuntimeError, TypeError):
                pass
        busy_attempts = transport_attempts = 0
        while True:
            try:
                start = time.perf_counter()
                with self.client.stream("POST", "/v1/audio/speech", data=form, files=files) as r:
                    if r.status_code in (409, 503):
                        wait_reason = "已有合成任务运行" if r.status_code == 409 else "服务暂不可用"
                        if busy_attempts >= len(self.BUSY_DELAYS):
                            raise RuntimeError(
                                f"Breeze TTS 2 {wait_reason}（HTTP {r.status_code}）。"
                                "已保留完成的片段，请稍后重试。"
                            )
                        delay = self.BUSY_DELAYS[busy_attempts]
                        busy_attempts += 1
                        if self.on_wait:
                            self.on_wait(f"Breeze {wait_reason}，{delay} 秒后重试"
                                         f"（{busy_attempts}/{len(self.BUSY_DELAYS)}）")
                        r.close()
                        time.sleep(delay)
                        continue
                    if not r.is_success:
                        hint = ("请检查台词、参考录音和文字稿" if r.status_code in (400, 413, 422)
                                else "请查看本机推理服务日志")
                        raise RuntimeError(f"Breeze TTS 2 合成失败（HTTP {r.status_code}），{hint}")
                    if (r.headers.get("x-sample-rate") != str(RATE)
                            or r.headers.get("x-sample-format") != "s16le"
                            or not r.headers.get("content-type", "").startswith("audio/pcm")):
                        raise RuntimeError("未知的音频格式，已停止写入")
                    raw = bytearray()
                    first = None
                    for chunk in r.iter_bytes():
                        if not chunk:
                            continue
                        if first is None:
                            first = time.perf_counter() - start
                        raw.extend(chunk)
                elapsed = time.perf_counter() - start
                break
            except httpx.TransportError as exc:
                if transport_attempts >= 4:
                    raise RuntimeError("Breeze TTS 2 连接中断，请检查本机服务后重试") from exc
                time.sleep(2**transport_attempts)
                transport_attempts += 1
        if not raw or len(raw) % 2:
            raise ValueError("响应为空或 PCM 采样不完整")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        check(x)
        if len(x)/RATE >= self.limit_s - 0.1:
            raise ValueError("已触及服务时长上限，须在自然语义边界分句")
        data = wav_bytes(x)
        record = dict(key=key, request=request, first_s=first, elapsed_s=elapsed,
                      samples=len(x), wav_hash=digest(data), cached=False)
        atomic_write(wav, data)
        write_json(receipt, record)
        return x, record

