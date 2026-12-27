from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

import numpy as np

from audio_drama.config import Config

cfg = Config()
DEFAULT_COSYVOICE_DIR = os.environ.get(
    "COSYVOICE3_MODEL_DIR",
    cfg.COSYVOICE_MODEL_DIR,
).strip()


def load_cosyvoice_model(
    model_dir: str = DEFAULT_COSYVOICE_DIR,
    device: str = "cuda",
):
    """加载 CosyVoice 2.0/3.0 模型，安全处理旧 checkpoint 兼容性。"""
    import torch
    _orig_load = torch.load

    def _safe_load(*a, **kw):
        kw.pop('weights_only', None)
        return _orig_load(*a, **kw)

    torch.load = _safe_load

    from cosyvoice.cli.cosyvoice import AutoModel

    cosyvoice = AutoModel(model_dir=model_dir)
    if device == "cpu" and torch.cuda.is_available():
        cosyvoice.model.to("cpu")

    torch.load = _orig_load
    return cosyvoice


_EMOTION_MAP = {
    "neutral": "",
    "happy": "请用开心的语气说",
    "sad": "请用伤心的语气说",
    "angry": "请用生气的语气说",
    "fearful": "请用紧张的语气说",
    "surprised": "请用惊讶的语气说",
    "suppressed_sadness": "请用压抑悲伤的语气说",
    "excited": "请用兴奋的语气说",
    "calm": "请用平静的语气说",
    "anxious": "请用焦虑的语气说",
    "tender": "请用温柔的语气说",
    "mocking": "请用嘲讽的语气说",
    "hesitant": "请用犹豫的语气说",
    "开心": "请用开心的语气说",
    "伤心": "请用伤心的语气说",
    "生气": "请用生气的语气说",
    "愤怒": "请用生气的语气说",
    "紧张": "请用紧张的语气说",
    "惊讶": "请用惊讶的语气说",
    "压抑悲伤": "请用压抑悲伤的语气说",
    "兴奋": "请用兴奋的语气说",
    "平静": "请用平静的语气说",
    "焦虑": "请用焦虑的语气说",
    "温柔": "请用温柔的语气说",
    "嘲讽": "请用嘲讽的语气说",
    "戏谑": "请用戏谑的语气说",
    "犹豫": "请用犹豫的语气说",
    "宠溺": "请用宠溺的语气说",
    "委屈": "请用委屈的语气说",
    "撒娇": "请用撒娇的语气说",
    "感激": "请用感激的语气说",
    "严肃": "请用严肃的语气说",
    "害怕": "请用害怕的语气说",
    "悲伤": "请用伤心的语气说",
    "厌恶": "请用厌恶的语气说",
    "轻蔑": "请用轻蔑的语气说",
    "疑惑": "请用疑惑的语气说",
    "得意": "请用得意的语气说",
    "疲惫": "请用疲惫的语气说",
}

_CV3_STYLE_MAP = {
    "peppa_pig": "我想体验一下小猪佩奇风格，可以吗？",
    "robot": "你可以尝试用机器人的方式解答吗？",
    "grandpa": "请用慈祥老爷爷的声音说",
    "child": "请用活泼小孩的声音说",
    "gentle": "请用温柔知性的女声说",
    "deep": "请用低沉磁性的男声说",
    "storytelling": "请用讲故事的语气说",
}

_NARRATION_EMOTION_MAP = {
    "sad": "伤感",
    "happy": "轻快",
    "angry": "激动",
    "fearful": "紧张",
    "surprised": "惊讶",
    "disgusted": "压抑",
}

_SPEECH_RATE_MAP = {
    "slow": "请用缓慢的语速说",
    "normal": "",
    "fast": "请用快速的语速说",
}


def _resolve_emotion_instruct(emotion: str) -> str:
    if emotion in _EMOTION_MAP:
        return _EMOTION_MAP[emotion]

    emotion_lower = emotion.lower()
    for key, value in _EMOTION_MAP.items():
        if key.lower() == emotion_lower and value:
            return value

    if emotion_lower in _CV3_STYLE_MAP:
        return _CV3_STYLE_MAP[emotion_lower]

    if any('\u4e00' <= ch <= '\u9fff' for ch in emotion) and emotion not in ("neutral", ""):
        return f"请用{emotion}的语气说"

    return ""


def build_cosyvoice_instruct(
    emotion: str = "neutral",
    intensity: float = 0.5,
    speech_rate: str = "normal",
    *,
    voice_desc: Optional[str] = None,
    include_speech_rate: bool = False,
    is_narration: bool = False,
) -> str:
    parts = []

    if is_narration and emotion not in ("neutral", ""):
        cn_emotion = _NARRATION_EMOTION_MAP.get(emotion, emotion)
        parts.append(f"请用讲故事的语气说，带一点{cn_emotion}的感觉")
    else:
        emotion_base = _resolve_emotion_instruct(emotion)
        if emotion_base:
            if intensity >= 0.7:
                emotion_instruct = emotion_base.replace("请用", "请用非常")
                parts.append(emotion_instruct)
            elif intensity >= 0.35:
                parts.append(emotion_base)

    if include_speech_rate:
        rate = _SPEECH_RATE_MAP.get(speech_rate, "")
        if rate:
            parts.append(rate)

    if not parts:
        parts.append("请用自然的语气说")

    if voice_desc:
        parts.append(voice_desc)

    instruct_body = "，".join(parts)
    return f"You are a helpful assistant. {instruct_body}.<|endofprompt|>"


def synthesize_with_emotion(
    model,
    text: str,
    ref_audio: str,
    instruct: str,
    *,
    stream: bool = False,
    target_sr: int = 22050,
    speed: float = 1.0,
) -> Tuple[np.ndarray, int]:
    import torch

    gen = model.inference_instruct2(
        tts_text=text,
        instruct_text=instruct,
        prompt_wav=ref_audio,
        speed=speed,
        stream=stream,
    )

    chunks = []
    for result in gen:
        speech = result["tts_speech"]
        if isinstance(speech, torch.Tensor):
            speech = speech.cpu().numpy()
        if speech.ndim == 2:
            speech = speech.squeeze(0)
        chunks.append(speech)

    if not chunks:
        raise RuntimeError("CosyVoice 合成未产生任何输出")

    audio = np.concatenate(chunks)
    sr = model.sample_rate
    return audio, sr


_RATE_TO_SPEED = {"slow": 0.9, "normal": 1.0, "fast": 1.12}


def synthesize_with_prosody(
    model,
    text: str,
    ref_audio: str,
    instruct: str,
    semantic: Optional[Any] = None,
    *,
    stream: bool = False,
    target_sr: int = 22050,
    max_prosody_markers: int = 3,
    enable_prosody: bool = True,
    enable_instruct: bool = True,
    skip_semantic: bool = False,
    speed: float = 1.0,
) -> Tuple[np.ndarray, int, List[str]]:
    applied: List[str] = []

    if skip_semantic and semantic is not None:
        try:
            semantic.emotion = "neutral"
            semantic.intensity = 0.0
            semantic.speech_rate = "normal"
        except AttributeError:
            pass

    if not enable_instruct:
        instruct = "<|endofprompt|>"

    if enable_prosody:
        if semantic is not None and not _has_prosody_markers(text):
            from prosody_injector import inject_prosody
            rich_text, applied = inject_prosody(text, semantic, max_markers=max_prosody_markers)
            if applied:
                text = rich_text

    audio, sr = synthesize_with_emotion(model=model, text=text, ref_audio=ref_audio, instruct=instruct, stream=stream, target_sr=target_sr, speed=speed)
    return audio, sr, applied


def _has_prosody_markers(text: str) -> bool:
    import re
    markers = [
        r"\[breath\]", r"\[quick_breath\]", r"\[laughter\]",
        r"\[sigh\]", r"\[cry\]", r"\[sniffle\]",
        r"<strong>", r"</strong>",
    ]
    return any(re.search(m, text) for m in markers)


def synthesize_zero_shot(
    model,
    text: str,
    ref_audio: str,
) -> Tuple[np.ndarray, int]:
    import torch

    if hasattr(model, "inference_zero_shot"):
        gen = model.inference_zero_shot(text, ref_audio)
    else:
        gen = model.inference_instruct2(
            tts_text=text,
            instruct_text="",
            prompt_wav=ref_audio,
            stream=False,
        )

    chunks = []
    for result in gen:
        speech = result["tts_speech"] if "tts_speech" in result else result.get("speech")
        if isinstance(speech, torch.Tensor):
            speech = speech.cpu().numpy()
        if speech.ndim == 2:
            speech = speech.squeeze(0)
        chunks.append(speech)

    if not chunks:
        raise RuntimeError("CosyVoice zero-shot synthesis produced no output")

    audio = np.concatenate(chunks)
    sr = model.sample_rate
    return audio, sr


def load_cosyvoice_for_clone(model_dir: str = DEFAULT_COSYVOICE_DIR):
    return load_cosyvoice_model(model_dir)
