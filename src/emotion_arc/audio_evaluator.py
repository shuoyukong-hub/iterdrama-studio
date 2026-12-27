from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


@dataclass
class VoiceMatchReport:
    speaker_id: str = ""
    target_pitch: float = 3.0
    target_energy: float = 3.0
    target_speech_rate: float = 3.0
    actual_pitch: float = 3.0
    actual_energy: float = 3.0
    actual_speech_rate: float = 3.0
    pitch_gap: float = 0.0
    energy_gap: float = 0.0
    rate_gap: float = 0.0
    match_score: float = 0.0
    verdict: str = "unknown"


@dataclass
class QualityReport:
    duration_s: float = 0.0
    rms_db: float = -99.0
    peak_db: float = -99.0
    is_too_quiet: bool = False
    is_clipping: bool = False
    is_too_short: bool = False
    silence_ratio: float = 0.0
    has_excess_silence: bool = False
    quality_score: float = 1.0
    flags: List[str] = field(default_factory=list)


@dataclass
class ConsistencyReport:
    character_name: str = ""
    age_group: int = 3
    personality: str = ""
    voice_match_score: float = 3.0
    quality_score: float = 3.0
    character_fit_score: float = 3.0
    overall_score: float = 3.0
    comments: List[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    segment_index: int = 0
    speaker: str = ""
    text_preview: str = ""
    voice_match: VoiceMatchReport = field(default_factory=VoiceMatchReport)
    quality: QualityReport = field(default_factory=QualityReport)
    consistency: ConsistencyReport = field(default_factory=ConsistencyReport)
    passed: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)


PITCH_BINS = [
    (0,   120, 1),
    (120, 160, 2),
    (160, 220, 3),
    (220, 300, 4),
    (300, 999, 5),
]

ENERGY_BINS = [
    (0.0,   0.01, 1),
    (0.01,  0.03, 2),
    (0.03,  0.07, 3),
    (0.07,  0.15, 4),
    (0.15,  9.99, 5),
]

RATE_BINS = [
    (0.0, 1.5, 1),
    (1.5, 2.5, 2),
    (2.5, 3.5, 3),
    (3.5, 5.0, 4),
    (5.0, 99,  5),
]


def _bin_value(value: float, bins: List[Tuple[float, float, int]]) -> int:
    for lo, hi, label in bins:
        if lo <= value < hi:
            return label
    return 3


def extract_acoustic_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    if not HAS_LIBROSA:
        return {"pitch_hz": 0, "pitch_level": 3, "rms": 0, "energy_level": 3,
                "onset_rate": 0, "rate_level": 3}

    if len(audio) < int(sr * 0.3):
        audio_padded = np.pad(audio, (0, int(sr * 0.5) - len(audio)))
    else:
        audio_padded = audio

    try:
        f0, voiced_flag, _ = librosa.pyin(
            audio_padded.astype(np.float64),
            fmin=50, fmax=500, sr=sr, fill_na=0,
        )
        f0_voiced = f0[f0 > 0]
        pitch_hz = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
        pitch_level = _bin_value(pitch_hz, PITCH_BINS)

        rms = librosa.feature.rms(y=audio_padded.astype(np.float64))[0]
        rms_mean = float(np.mean(rms))
        energy_level = _bin_value(rms_mean, ENERGY_BINS)

        onset_env = librosa.onset.onset_strength(y=audio_padded.astype(np.float64), sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        duration = len(audio_padded) / sr
        onset_rate = len(onsets) / max(duration, 0.5)
        rate_level = _bin_value(onset_rate, RATE_BINS)

        return {
            "pitch_hz": round(pitch_hz, 1),
            "pitch_level": pitch_level,
            "rms": round(rms_mean, 6),
            "energy_level": energy_level,
            "onset_rate": round(onset_rate, 2),
            "rate_level": rate_level,
        }
    except Exception:
        return {"pitch_hz": 0, "pitch_level": 3, "rms": 0, "energy_level": 3,
                "onset_rate": 2.5, "rate_level": 3}


def verify_voice_match(
    audio: np.ndarray,
    sr: int,
    target_vector: Dict[str, float],
    speaker_id: str,
) -> VoiceMatchReport:
    rpt = VoiceMatchReport(speaker_id=speaker_id)
    feats = extract_acoustic_features(audio, sr)
    rpt.target_pitch = target_vector.get("pitch", 3)
    rpt.target_energy = target_vector.get("energy", 3)
    rpt.target_speech_rate = target_vector.get("speech_rate", 3)
    rpt.actual_pitch = feats["pitch_level"]
    rpt.actual_energy = feats["energy_level"]
    rpt.actual_speech_rate = feats["rate_level"]

    rpt.pitch_gap = abs(rpt.target_pitch - rpt.actual_pitch)
    rpt.energy_gap = abs(rpt.target_energy - rpt.actual_energy)
    rpt.rate_gap = abs(rpt.target_speech_rate - rpt.actual_speech_rate)

    max_gap = 4.0
    pitch_m = max(0, 1 - rpt.pitch_gap / max_gap)
    energy_m = max(0, 1 - rpt.energy_gap / max_gap)
    rate_m = max(0, 1 - rpt.rate_gap / max_gap)
    rpt.match_score = round((pitch_m * 0.3 + energy_m * 0.35 + rate_m * 0.35), 3)

    total_gap = rpt.pitch_gap + rpt.energy_gap + rpt.rate_gap
    if total_gap <= 2:
        rpt.verdict = "good"
    elif total_gap <= 4:
        rpt.verdict = "acceptable"
    else:
        rpt.verdict = "mismatch"

    return rpt


def check_audio_quality(audio: np.ndarray, sr: int) -> QualityReport:
    rpt = QualityReport()
    if len(audio) == 0:
        rpt.flags.append("empty")
        rpt.quality_score = 0.0
        return rpt

    rpt.duration_s = len(audio) / sr
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    rpt.rms_db = 20 * math.log10(max(rms, 1e-10))
    peak = float(np.max(np.abs(audio)))
    rpt.peak_db = 20 * math.log10(max(peak, 1e-10))

    if rpt.rms_db < -40:
        rpt.is_too_quiet = True
        rpt.flags.append("too_quiet")
    if peak >= 1.0:
        rpt.is_clipping = True
        rpt.flags.append("clipping")
    if rpt.duration_s < 0.3:
        rpt.is_too_short = True
        rpt.flags.append("too_short")
    if rpt.duration_s > 30:
        rpt.flags.append("too_long")

    frame_len = int(sr * 0.05)
    if frame_len > 0 and len(audio) >= frame_len:
        n_frames = len(audio) // frame_len
        silent_frames = 0
        for i in range(n_frames):
            frame = audio[i * frame_len:(i + 1) * frame_len]
            frame_rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
            if 20 * math.log10(max(frame_rms, 1e-10)) < -45:
                silent_frames += 1
        rpt.silence_ratio = round(silent_frames / max(n_frames, 1), 3)
        if rpt.silence_ratio > 0.5:
            rpt.has_excess_silence = True
            rpt.flags.append("excess_silence")

    score = 1.0
    if rpt.is_too_quiet: score -= 0.3
    if rpt.is_clipping: score -= 0.3
    if rpt.is_too_short: score -= 0.2
    if rpt.has_excess_silence: score -= 0.2
    if rpt.duration_s > 30: score -= 0.1
    rpt.quality_score = max(0, round(score, 2))
    return rpt


def score_character_fit(
    target_vector: Dict[str, float],
    actual_features: Dict[str, float],
    char_profile: Dict[str, Any],
) -> Tuple[float, List[str]]:
    age_gap = abs(target_vector.get("age_group", 3) - actual_features.get("_age_estimate", 3))
    energy_gap = abs(target_vector.get("energy", 3) - actual_features.get("energy_level", 3))
    comments = []

    if age_gap == 0: age_score = 5
    elif age_gap == 1: age_score = 4
    elif age_gap == 2:
        age_score = 2
        comments.append(f"年龄偏差较大(gap={age_gap})")
    else:
        age_score = 1
        comments.append(f"年龄严重错配(gap={age_gap})")

    if energy_gap <= 0: energy_score = 5
    elif energy_gap == 1: energy_score = 4
    elif energy_gap == 2:
        energy_score = 3
        comments.append(f"能量偏差(gap={energy_gap})")
    else:
        energy_score = 1
        comments.append(f"能量严重错配(gap={energy_gap})")

    fit_score = (age_score * 0.6 + energy_score * 0.4)
    return round(fit_score, 1), comments


def score_consistency(
    voice_match_rpt: VoiceMatchReport,
    quality_rpt: QualityReport,
    target_vector: Dict[str, float],
    char_profile: Dict[str, Any],
) -> ConsistencyReport:
    rpt = ConsistencyReport(
        character_name=char_profile.get("name", "unknown"),
        age_group=char_profile.get("age_group", 3),
        personality=char_profile.get("personality", ""),
    )
    vm_score = 1 + voice_match_rpt.match_score * 4
    rpt.voice_match_score = round(vm_score, 1)
    q_score = 1 + quality_rpt.quality_score * 4
    rpt.quality_score = round(q_score, 1)

    actual_feats = {
        "_age_estimate": target_vector.get("age_group", 3),
        "energy_level": voice_match_rpt.actual_energy,
    }
    fit, fit_comments = score_character_fit(target_vector, actual_feats, char_profile)
    rpt.character_fit_score = fit

    overall = vm_score * 0.5 + q_score * 0.2 + fit * 0.3
    rpt.overall_score = round(overall, 1)

    rpt.comments = []
    if voice_match_rpt.verdict == "mismatch":
        rpt.comments.append("音色匹配偏差较大")
    elif voice_match_rpt.verdict == "acceptable":
        rpt.comments.append("音色匹配可接受")
    else:
        rpt.comments.append("音色匹配良好")
    rpt.comments.extend(quality_rpt.flags)
    rpt.comments.extend(fit_comments)
    return rpt


class AudioEvaluator:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._summaries: List[Dict] = []

    def evaluate(
        self,
        audio: np.ndarray,
        sr: int,
        index: int,
        speaker_key: str,
        char_profile: Dict[str, Any],
        target_vector: Dict[str, float],
        voice_bindings: Dict[str, str],
        text_preview: str = "",
    ) -> EvaluationReport:
        speaker_id = voice_bindings.get(speaker_key, voice_bindings.get("narrator", "unknown"))
        voice_rpt = verify_voice_match(audio, sr, target_vector, speaker_id)
        quality_rpt = check_audio_quality(audio, sr)
        cons_rpt = score_consistency(voice_rpt, quality_rpt, target_vector, char_profile)

        report = EvaluationReport(
            segment_index=index,
            speaker=speaker_key,
            text_preview=text_preview[:60],
            voice_match=voice_rpt,
            quality=quality_rpt,
            consistency=cons_rpt,
            passed=voice_rpt.verdict != "mismatch" and quality_rpt.quality_score >= 0.5,
            raw={
                "index": index,
                "speaker": speaker_key,
                "speaker_id": speaker_id,
                "pitch_hz": voice_rpt.actual_pitch,
                "rms_db": quality_rpt.rms_db,
                "peak_db": quality_rpt.peak_db,
                "duration_s": quality_rpt.duration_s,
                "quality_flags": quality_rpt.flags,
                "voice_verdict": voice_rpt.verdict,
                "match_score": voice_rpt.match_score,
                "consistency_score": cons_rpt.overall_score,
            },
        )

        if self.verbose:
            self._print_segment(report)
        self._summaries.append(report.raw)
        return report

    def summary(self) -> Dict[str, Any]:
        if not self._summaries:
            return {"total_segments": 0}
        total = len(self._summaries)
        passed = sum(1 for s in self._summaries if s.get("quality_flags") == [])
        mismatches = sum(1 for s in self._summaries if s.get("voice_verdict") == "mismatch")
        avg_consistency = np.mean([s.get("consistency_score", 3) for s in self._summaries])
        avg_match = np.mean([s.get("match_score", 0.5) for s in self._summaries])
        return {
            "total_segments": total,
            "passed_quality": passed,
            "quality_pass_rate": f"{passed}/{total}",
            "voice_mismatches": mismatches,
            "mismatch_rate": f"{mismatches}/{total}",
            "avg_consistency_score": round(float(avg_consistency), 2),
            "avg_match_score": round(float(avg_match), 3),
        }

    def _print_segment(self, rpt: EvaluationReport):
        icon = "✓" if rpt.passed else "✗"
        flags = ",".join(rpt.quality.flags) if rpt.quality.flags else "clean"
        print(
            f"  {icon} seg {rpt.segment_index:2d} | "
            f"{rpt.speaker:<10} | "
            f"match={rpt.voice_match.match_score:.2f} "
            f"({rpt.voice_match.verdict}) | "
            f"qual={rpt.quality.quality_score:.2f} "
            f"[{flags}] | "
            f"fit={rpt.consistency.overall_score:.1f}/5"
        )

    def save_log(self, path: str):
        log = {"summary": self.summary(), "segments": [s.raw for s in self._summaries]}
        with open(path, "w") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        if self.verbose:
            print(f"\n[Evaluator] 日志已保存: {path}")


def evaluate_segment(
    audio: np.ndarray,
    sr: int,
    index: int,
    speaker_key: str,
    char_profile: Dict[str, Any],
    target_vector: Dict[str, float],
    voice_bindings: Dict[str, str],
    text_preview: str = "",
) -> Dict[str, Any]:
    evaluator = AudioEvaluator(verbose=False)
    rpt = evaluator.evaluate(audio, sr, index, speaker_key, char_profile, target_vector, voice_bindings, text_preview)
    return rpt.raw
