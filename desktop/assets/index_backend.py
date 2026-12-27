"""IndexTTS2 adapter used inside the isolated model worker."""
import math
import os
from pathlib import Path
import sys

# Order defined by IndexTTS2's emotion matrix.
EMOTIONS = ("happy", "angry", "sad", "fearful", "disgusted", "melancholic", "surprised", "neutral")


def emotion_vector(performance):
    emotion = performance.get("emotion", "neutral")
    strength = float(performance.get("intensity", 0.5))
    if emotion not in EMOTIONS or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError(f"无效的情绪或强度：{emotion} / {strength}")
    values = [0.0] * len(EMOTIONS)
    values[EMOTIONS.index(emotion)] = strength
    return values


def index_backend(directory):
    checkpoints = Path(directory).resolve()
    # Upstream resolves the auxiliary HF cache and normalization assets from cwd.
    os.chdir(checkpoints.parent)
    sys.path.insert(0, str(checkpoints.parent))
    from indextts.infer_v2 import IndexTTS2
    import torch

    # Prevent spill into shared GPU memory when another inference job is active.
    use_gpu = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 1024**3
    if not use_gpu:
        torch.set_num_threads(min(6, torch.get_num_threads()))
    model = IndexTTS2(cfg_path=str(checkpoints / "config.yaml"), model_dir=str(checkpoints),
                      device="cuda:0" if use_gpu else "cpu", use_fp16=use_gpu, use_cuda_kernel=False)

    def speak(item):
        rate, samples = model.infer(
            spk_audio_prompt=item["reference_audio"], text=item["text"], output_path=None,
            emo_vector=emotion_vector(item["performance"]), emo_alpha=1.0, use_random=False,
        )
        return samples.astype("float32") / 32768.0, rate

    return speak
