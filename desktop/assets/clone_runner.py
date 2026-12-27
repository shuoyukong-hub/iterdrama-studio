"""Entry point for the user's local inference environment. Reads one job from stdin."""

import importlib.util
import json
import os
from pathlib import Path
import sys


def qwen_backend(directory):
    import torch
    from qwen_tts import Qwen3TTSModel

    gpu = torch.cuda.is_available()
    if not gpu:
        torch.set_num_threads(min(6, torch.get_num_threads()))
    dtype = (
        torch.float32
        if not gpu
        else torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    model = Qwen3TTSModel.from_pretrained(
        directory,
        device_map="cuda:0" if gpu else "cpu",
        dtype=dtype,
        attn_implementation="eager",
        local_files_only=True,
    )
    prompts = {}

    def speak(item):
        key = (item["reference_audio"], item["reference_text"])
        if key not in prompts:
            import soundfile as sf

            prompts[key] = model.create_voice_clone_prompt(
                ref_audio=sf.read(key[0], dtype="float32"),
                ref_text=key[1] or None,
                x_vector_only_mode=not bool(key[1]),
            )
        waves, rate = model.generate_voice_clone(
            text=item["text"], language="Chinese", voice_clone_prompt=prompts[key]
        )
        return waves[0], rate

    return speak


def custom_backend(directory, adapter):
    path = Path(adapter)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("iterdrama_user_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.load_model(directory)

    def speak(item):
        return module.synthesize(
            model,
            text=item["text"],
            reference_audio=item["reference_audio"],
            reference_text=item["reference_text"],
            performance=item["performance"],
        )

    return speak


def main():
    # Wait until the desktop worker has attached this process to its Windows job.
    job = json.loads(sys.stdin.buffer.readline().decode("utf8"))
    target = Path(job["temporary"])
    try:
        import numpy as np
        import soundfile as sf

        from index_backend import index_backend

        def set_seed(value):
            import random
            import torch

            random.seed(value)
            np.random.seed(value)
            torch.manual_seed(value)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(value)

        if job["engine"] == "index_tts2":
            checkpoint = Path(job["model_dir"]).resolve()
            os.environ["HF_HUB_CACHE"] = str(checkpoint / "hf_cache")
            if any("seed" in item for item in job["items"]):
                set_seed(13030)
        speak = (
            index_backend(job["model_dir"]) if job["engine"] == "index_tts2" else
            qwen_backend(job["model_dir"])
            if job["engine"] == "qwen_base"
            else custom_backend(job["model_dir"], job["adapter"])
        )
        for i, item in enumerate(job["items"]):
            if job["engine"] == "index_tts2" and "seed" in item:
                set_seed(int(item["seed"]))
            samples, rate = speak(item)
            samples = np.asarray(samples, dtype=np.float32)
            if samples.ndim == 2 and samples.shape[1] in (1, 2):
                samples = samples.mean(axis=1)
            if not (
                samples.ndim == 1
                and samples.size
                and np.isfinite(samples).all()
                and 8000 <= rate <= 192000
            ):
                raise ValueError("模型输出需要有效的一维音频和采样率")
            tmp = target / "writing.wav"
            sf.write(tmp, samples, int(rate), subtype="FLOAT")
            os.replace(tmp, target / f"{i}.wav")
    except Exception as exc:
        (target / "error.txt").write_text(
            f"{type(exc).__name__}: {exc}"[:900], encoding="utf8"
        )
        raise


if __name__ == "__main__":
    main()
