from __future__ import annotations

import os
from pathlib import Path


def registry_paths(project_dir):
    """Resolve voice metadata without copying a user's recordings into the package."""
    primary = os.environ.get("SPEAKER_REGISTRY_PATH", "").strip()
    detailed = os.environ.get("SPEAKER_REGISTRY_V2_PATH", "").strip()
    folder = Path(project_dir) / "configs"
    first = Path(primary).expanduser() if primary else folder / "speaker_registry.json"
    if detailed:
        second = Path(detailed).expanduser()
    else:
        # A private registry must never borrow unrelated IDs from the project bank.
        second = first if primary else folder / "speaker_registry_v2.json"
    return first.absolute(), second.absolute()


class Config:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self.PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.SRC_DIR = str(Path(__file__).resolve().parents[1])
        self.DIALOGUE_DIR = os.path.join(self.SRC_DIR, "dialogue")
        self.AUDIO_DRAMA_DIR = os.path.join(self.SRC_DIR, "audio_drama")
        self.EMOTION_ARC_DIR = os.path.join(self.SRC_DIR, "emotion_arc")

        primary, detailed = registry_paths(self.PROJECT_DIR)
        self.SPEAKER_REGISTRY_PATH = str(primary)
        self.SPEAKER_REGISTRY_V2_PATH = str(detailed)

        self.COSYVOICE_SRC = os.path.expanduser(os.environ.get(
            "COSYVOICE_SRC", "~/桌面/ATTS/vendor/cosyvoice"
        ))
        self.COSYVOICE_MODEL_DIR = os.path.expanduser(os.environ.get(
            "COSYVOICE3_MODEL_DIR", "~/桌面/AUTOTTS/TTS/Fun-CosyVoice3-0.5B"
        ))

        # ── 本机 Breeze TTS 2（默认）及兼容后端──────────────────────────────
        self.TTS_BACKEND = os.environ.get("TTS_BACKEND", "").strip().lower() or "breeze"
        self.BREEZE_URL = os.environ.get("BREEZE_URL", "http://127.0.0.1:7860").strip()
        self.BREEZE_VOICES = os.path.expanduser(os.environ.get("BREEZE_VOICES", "").strip())
        self.INDEX_TTS_DIR = os.path.expanduser(os.environ.get(
            "INDEX_TTS_DIR", os.path.join(self.PROJECT_DIR, "mod", "IndexTTS-2.5")
        ))
        self.INDEX_TTS_VENDOR = os.path.join(self.PROJECT_DIR, "vendor", "index-tts")
        self.DEFAULT_REF_AUDIO = os.path.join(
            self.PROJECT_DIR, "configs", "voice_refs", "zh_local_male.wav"
        )
        self.DEFAULT_REF_TEXT = "我受够了！每次都是这样，你到底想怎么样！"
        self.DEFAULT_OUTPUT = os.path.join(self.PROJECT_DIR, "output", "audio_drama_output.wav")
        self.DEFAULT_NARRATOR = "aishell3_ssb0261"

    @classmethod
    def ensure_import_paths(cls):
        cfg = cls()
        import sys
        for d in [cfg.SRC_DIR, cfg.DIALOGUE_DIR, cfg.AUDIO_DRAMA_DIR, cfg.EMOTION_ARC_DIR]:
            if d not in sys.path:
                sys.path.insert(0, d)
        if cfg.COSYVOICE_SRC not in sys.path and os.path.isdir(cfg.COSYVOICE_SRC):
            sys.path.insert(0, cfg.COSYVOICE_SRC)
            _matcha = os.path.join(cfg.COSYVOICE_SRC, "third_party", "Matcha-TTS")
            if _matcha not in sys.path and os.path.isdir(_matcha):
                sys.path.insert(0, _matcha)
