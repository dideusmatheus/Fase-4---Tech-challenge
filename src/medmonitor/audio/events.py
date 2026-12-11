"""Converte características, termos e análise textual em eventos comuns."""

from __future__ import annotations

from typing import Any

import pandas as pd

from medmonitor.audio.ports import TextInsights
from medmonitor.audio.terms import CriticalTerm
from medmonitor.audio.vocal_rules import AudioEventCandidate
from medmonitor.config.settings import AudioConfig
from medmonitor.core.models import AnomalyEvent, AudioEventKind, Modality, Severity


def to_events(
    candidates: list[AudioEventCandidate],
    terms: list[CriticalTerm],
    insights: TextInsights | None,
    settings: AudioConfig,
    duration_s: float,
) -> list[AnomalyEvent]:
    start = settings.recording_start
    end = start + pd.Timedelta(seconds=max(0.0, duration_s))
    events = [
        _event(
            settings,
            start,
            end,
            candidate.kind,
            "audio_vocal_rules",
            f"audio:{candidate.kind.value}",
            candidate.severity,
            candidate.score,
            candidate.description,
            candidate.evidence,
        )
        for candidate in candidates
    ]

    for term in terms:
        severity = (
            Severity.CRITICAL
            if term.severity >= Severity.HIGH
            else Severity.HIGH
        )
        events.append(
            _event(
                settings,
                start,
                end,
                AudioEventKind.CRITICAL_TERM,
                "audio_local_lexicon",
                f"audio:term:{term.phrase}",
                severity,
                min(1.0, 0.55 + int(term.severity) * 0.1),
                f"Termo clínico crítico encontrado: {term.matched_text!r}.",
                {
                    "phrase": term.phrase,
                    "matched_text": term.matched_text,
                    "start": term.start,
                    "end": term.end,
                    "lexicon_severity": term.severity.name,
                },
            )
        )

    if insights and insights.sentiment.strip().upper() == "NEGATIVE":
        events.append(
            _event(
                settings,
                start,
                end,
                AudioEventKind.NEGATIVE_SENTIMENT,
                f"audio_nlp:{insights.provider or 'unknown'}",
                "audio:negative_sentiment",
                Severity.LOW,
                float(insights.sentiment_scores.get("Negative", 0.0)),
                "Sentimento negativo na transcrição; isoladamente não gera alerta.",
                {
                    "sentiment": insights.sentiment,
                    "scores": dict(insights.sentiment_scores),
                    "provider": insights.provider,
                },
            )
        )
    return sorted(events, key=lambda event: (-event.severity, -event.score, event.start))


def _event(
    settings: AudioConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    kind: AudioEventKind,
    method: str,
    signal: str,
    severity: Severity,
    score: float,
    description: str,
    evidence: dict[str, Any],
) -> AnomalyEvent:
    return AnomalyEvent.build(
        subject_id=settings.patient_id,
        hadm_id=None,
        stay_id=None,
        modality=Modality.AUDIO,
        kind=kind.value,
        method=method,
        signal=signal,
        start=start,
        end=end,
        severity=severity,
        score=score,
        description=description,
        evidence=evidence,
    )
