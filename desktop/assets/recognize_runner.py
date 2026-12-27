"""Offline SenseVoiceSmall transcription. Runs in a separate, CPU-only environment."""
import json
import math
import os
from pathlib import Path
import re
import sys


def main():
    job = json.loads(sys.stdin.buffer.readline().decode("utf8"))
    target = Path(job["temporary"])
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        MODELSCOPE_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
    )
    try:
        from importlib.metadata import version
        import random
        import torch
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        from funasr import AutoModel

        folder = Path(job["model_dir"]).resolve(strict=True)
        if not (folder / "model.pt").is_file() or not (folder / "config.yaml").is_file():
            raise ValueError("请选用本机 SenseVoiceSmall 模型目录")
        engine = AutoModel(
            model=str(folder), device="cpu", ncpu=3, hub="ms",
            disable_update=True, disable_pbar=True, disable_log=True, trust_remote_code=False,
        )
        # Kaldi WavFrontend otherwise adds random dither to each frame.
        # A clip must not depend on the order, cache misses or batch size.
        frontend = engine.kwargs.get("frontend")
        stable_frontend = hasattr(frontend, "dither")
        if stable_frontend:
            frontend.dither = 0.0
        torch.use_deterministic_algorithms(True)
        for i, path in enumerate(job["items"]):
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            x, sr = sf.read(path, dtype="float32")
            if x.ndim != 1 or not x.size or not np.isfinite(x).all():
                raise ValueError("转写输入不是有效的单声道音频")
            div = math.gcd(sr, 16000)
            wave = resample_poly(x, 16000 // div, sr // div)
            resp = engine.generate(input=wave, language="zh", use_itn=False, disable_pbar=True)
            raw = resp[0].get("text", "") if resp else ""
            if not isinstance(raw, str):
                raise ValueError("转写结果格式无效")
            result = dict(
                text=re.sub(r"<\|.*?\|>", "", raw).strip(),
                tags=re.findall(r"<\|([^<>]*?)\|>", raw),
                model="SenseVoiceSmall", funasr=version("funasr"), rate=16000,
                seed=0, dither=0.0 if stable_frontend else None, torch=str(torch.__version__),
            )
            tmp = target / "writing.json"
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
            os.replace(tmp, target / f"{i}.json")
    except Exception as exc:
        (target / "error.txt").write_text(f"{type(exc).__name__}: {exc}"[:540], encoding="utf8")
        raise


if __name__ == "__main__":
    main()
