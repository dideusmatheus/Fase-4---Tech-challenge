"""Resultado detalhado de uma análise para relatórios e integração de pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from medmonitor.audio.ports import TextInsights, Transcript
from medmonitor.audio.terms import CriticalTerm
from medmonitor.core.models import AnomalyEvent


@dataclass(frozen=True)
class AudioAnalysisResult:
    audio_path: str
    features: dict[str, object]
    transcript: Transcript | None
    critical_terms: tuple[CriticalTerm, ...]
    insights: TextInsights | None
    events: tuple[AnomalyEvent, ...]
    speech_provider: str
    nlp_provider: str
    audio_sent_to_cloud: bool
    text_sent_to_cloud: bool
    privacy_message: str

    @property
    def duration_s(self) -> float:
        return float(self.features.get("duration_s", 0.0))
