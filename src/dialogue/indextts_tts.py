# -*- coding: utf-8 -*-
"""IndexTTS-2.5 TTS 后端（ATTS 项目集成版）。

接口与 dialogue.cosyvoice_tts 对齐，供 atts_bridge.synthesize_story 调用：
    - load_indextts_model()                     加载模型
    - synthesize_with_emotion(...)              逐句合成（情绪由 emo_vector 控制）
    - build_emo_vector(emotion, intensity)      项目情绪标签 → IndexTTS-2.5 8 维向量

情绪向量顺序（IndexTTS-2.5 官方）:
    [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Optional, Tuple

import numpy as np

from audio_drama.config import Config

cfg = Config()

# 项目 vendor 目录下的 IndexTTS 源码
_VENDOR = os.path.join(cfg.PROJECT_DIR, "vendor", "index-tts")
if os.path.isdir(_VENDOR) and _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

# ---------------------------------------------------------------------------
# 情绪标签映射: 项目 arc 的 7 种情绪 → IndexTTS-2.5 的 8 维
# ---------------------------------------------------------------------------
EMO_ORDER = {
    "happy": 0, "angry": 1, "sad": 2, "afraid": 3,
    "disgusted": 4, "melancholic": 5, "surprised": 6, "calm": 7,
}

# 项目 emotion_arc 的 VALID_EMOTIONS → IndexTTS 维度
PROJECT_TO_INDEX_EMO = {
    "neutral": "calm",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "surprised": "surprised",
    "fearful": "afraid",
    "disgusted": "disgusted",
}

# 语速 → duration_factor（IndexTTS-2.5 支持时长缩放，>1 变慢，<1 变快）
SPEECH_RATE_DURATION_FACTOR = {"slow": 1.18, "normal": 1.0, "fast": 0.85}


def build_emo_vector(emotion: str, intensity: float) -> list:
    """项目 (emotion, intensity) → IndexTTS-2.5 的 8 维情绪向量。

    intensity: 0~1 连续强度（来自情绪弧线采样）
    neutral → calm 维 = 1.0；其余情绪 → 对应维 = intensity
    """
    v = [0.0] * 8
    emotion = (emotion or "neutral").strip().lower()
    dim = PROJECT_TO_INDEX_EMO.get(emotion, "calm")
    v[EMO_ORDER[dim]] = max(0.0, min(1.0, float(intensity if intensity is not None else 0.0)))
    return v


def load_indextts_model(device: str = "cuda:0", use_bf16: bool = False, use_qwen_emo: bool = False):
    """加载 IndexTTS-2.5（本地 mod/IndexTTS-2.5）。

    Windows 上禁用自定义 CUDA kernel（use_cuda_kernel=False），走 PyTorch 回退。
    """
    from indextts.infer_v2_5 import IndexTTS2

    model_dir = cfg.INDEX_TTS_DIR
    cfg_path = os.path.join(model_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(
            f"IndexTTS-2.5 模型不存在: {model_dir}\n"
            f"请先下载: modelscope download --model IndexTeam/IndexTTS-2.5 --local_dir mod/IndexTTS-2.5"
        )
    return IndexTTS2(
        cfg_path=cfg_path,
        model_dir=model_dir,
        use_bf16=use_bf16,
        device=device,
        use_cuda_kernel=False,
        use_qwen_emo=use_qwen_emo,
    )


def synthesize_with_emotion(
    model,
    text: str,
    ref_audio: str,
    *,
    emotion: str = "neutral",
    intensity: float = 0.5,
    speech_rate: str = "normal",
    lang: str = "ZH",
    output_path: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, int]:
    """逐句合成：情绪由 emo_vector 显式控制，音色由 ref_audio 克隆。

    返回 (audio_float32, sample_rate)。
    """
    import soundfile as sf

    if not ref_audio or not os.path.isfile(ref_audio):
        raise FileNotFoundError(f"参考音频不存在: {ref_audio}")

    emo_vector = build_emo_vector(emotion, intensity)
    duration_factor = SPEECH_RATE_DURATION_FACTOR.get((speech_rate or "normal").strip().lower(), 1.0)

    tmp_out = output_path or os.path.join(
        tempfile.gettempdir(),
        f"indextts_{abs(hash((text, ref_audio, emotion, round(intensity, 2), speech_rate))) % 10 ** 8}.wav",
    )
    model.infer(
        spk_audio_prompt=ref_audio,
        text=text,
        output_path=tmp_out,
        lang=lang,
        emo_vector=emo_vector,
        duration_factor=duration_factor,
        verbose=verbose,
    )

    audio, sr = sf.read(tmp_out, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if output_path is None and os.path.isfile(tmp_out):
        try:
            os.remove(tmp_out)
        except OSError:
            pass
    return audio.astype(np.float32), int(sr)
