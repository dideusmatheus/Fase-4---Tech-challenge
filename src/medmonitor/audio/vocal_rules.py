"""Heurísticas acústicas locais; são sinais de triagem, não diagnóstico clínico."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from medmonitor.config.settings import AudioConfig
from medmonitor.core.models import AudioEventKind, Severity


@dataclass(frozen=True)
class AudioEventCandidate:
    kind: AudioEventKind
    severity: Severity
    score: float
    description: str
    evidence: dict[str, Any]


def evaluate_vocal_features(
    features: dict[str, Any], settings: AudioConfig
) -> list[AudioEventCandidate]:
    if features.get("quality_low", False):
        return [
            AudioEventCandidate(
                AudioEventKind.LOW_AUDIO_QUALITY,
                Severity.LOW,
                1.0,
                "Qualidade ou duração do áudio insuficiente para análise acústica confiável.",
                {key: features.get(key) for key in ("duration_s", "speech_duration_s", "mean_rms")},
            )
        ]

    evidence: dict[str, Any] = {
        key: features.get(key, 0.0)
        for key in (
            "mean_rms",
            "f0_mean_hz",
            "f0_std_hz",
            "pause_ratio",
            "mean_pause_s",
            "speech_rate_proxy_per_min",
            "pause_rate_per_min",
            "shimmer_percent",
            "voiced_ratio",
        )
    }
    candidates: list[AudioEventCandidate] = []

    f0_mean = float(features.get("f0_mean_hz", 0.0))
    f0_variability = float(features.get("f0_std_hz", 0.0)) / f0_mean if f0_mean else 0.0
    fatigue_indicators = (
        float(features.get("mean_rms", 0.0)) < settings.low_energy_rms,
        f0_variability >= settings.fatigue_f0_variability,
        float(features.get("pause_ratio", 0.0)) >= settings.fatigue_pause_ratio
        or float(features.get("mean_pause_s", 0.0)) >= settings.fatigue_pause_seconds,
        float(features.get("speech_rate_proxy_per_min", 0.0)) < settings.fatigue_speech_rate,
        float(features.get("voiced_ratio", 1.0)) <= settings.fatigue_voiced_ratio,
    )
    if sum(fatigue_indicators) >= 3:
        candidates.append(
            AudioEventCandidate(
                AudioEventKind.VOCAL_FATIGUE,
                Severity.MEDIUM,
                sum(fatigue_indicators) / len(fatigue_indicators),
                "Padrão vocal possivelmente compatível com cansaço; requer avaliação profissional.",
                {**evidence, "f0_variability": f0_variability},
            )
        )

    respiratory_indicators = (
        float(features.get("pause_rate_per_min", 0.0)) >= settings.respiratory_pause_rate,
        float(features.get("pause_ratio", 0.0)) >= settings.respiratory_pause_ratio,
        float(features.get("shimmer_percent", 0.0)) >= settings.respiratory_shimmer_percent,
    )
    if sum(respiratory_indicators) >= 2:
        candidates.append(
            AudioEventCandidate(
                AudioEventKind.RESPIRATORY_DISCOMFORT,
                Severity.HIGH,
                sum(respiratory_indicators) / len(respiratory_indicators),
                "Padrão de pausas ou instabilidade vocal que pode indicar desconforto respiratório.",
                {**evidence, "respiratory_indicators": sum(respiratory_indicators)},
            )
        )
    return candidates
