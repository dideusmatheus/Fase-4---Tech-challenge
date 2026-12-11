"""Modelos de domínio compartilhados por todas as modalidades (vitais, vídeo, áudio...)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

import pandas as pd


class Modality(str, Enum):
    VITALS = "vitals"
    PRESCRIPTION = "prescription"
    MOVEMENT = "movement"
    VIDEO = "video"  # etapa 1
    AUDIO = "audio"  # etapa 2


class AudioEventKind(str, Enum):
    VOCAL_FATIGUE = "vocal_fatigue"
    RESPIRATORY_DISCOMFORT = "respiratory_discomfort"
    CRITICAL_TERM = "critical_term"
    NEGATIVE_SENTIMENT = "negative_sentiment"
    LOW_AUDIO_QUALITY = "low_audio_quality"


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @property
    def label(self) -> str:
        return {1: "BAIXA", 2: "MÉDIA", 3: "ALTA", 4: "CRÍTICA"}[int(self)]


def _opt_int(value: Any) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


@dataclass(frozen=True)
class AnomalyEvent:
    """Anomalia detectada, independente da técnica ou da modalidade que a gerou.

    `signal` identifica a grandeza observada (ex.: "hr", "drug:insulin") e serve
    para correlacionar/deduplicar eventos de técnicas diferentes sobre o mesmo sinal.
    """

    modality: Modality
    kind: str
    method: str
    signal: str
    subject_id: int
    hadm_id: int | None
    stay_id: int | None
    start: pd.Timestamp
    end: pd.Timestamp
    severity: Severity
    score: float
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def build(*, subject_id: Any, hadm_id: Any, stay_id: Any, **kwargs: Any) -> AnomalyEvent:
        return AnomalyEvent(
            subject_id=int(subject_id),
            hadm_id=_opt_int(hadm_id),
            stay_id=_opt_int(stay_id),
            **kwargs,
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "modality": self.modality.value,
            "kind": self.kind,
            "method": self.method,
            "signal": self.signal,
            "subject_id": self.subject_id,
            "hadm_id": self.hadm_id,
            "stay_id": self.stay_id,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "severity": self.severity.name,
            "score": round(float(self.score), 3),
            "description": self.description,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class Alert:
    """Alerta para a equipe médica, gerado a partir de um AnomalyEvent."""

    alert_id: str
    event: AnomalyEvent
    recipients: tuple[str, ...]
    message: str

    def to_record(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "severity": self.event.severity.name,
            "modality": self.event.modality.value,
            "recipients": list(self.recipients),
            "message": self.message,
            "event": self.event.to_record(),
        }
