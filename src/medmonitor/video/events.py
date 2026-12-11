"""Converte desvios do vídeo em AnomalyEvent, o formato comum que alimenta o motor de alertas."""

from __future__ import annotations

import pandas as pd

from medmonitor.config.settings import VideoConfig
from medmonitor.core.models import AnomalyEvent, Modality
from medmonitor.video.deviations import Deviation

METHOD = "video_rules"


def to_events(deviations: list[Deviation], config: VideoConfig) -> list[AnomalyEvent]:
    """Segundos de vídeo viram timestamps a partir do início simulado da sessão."""
    return [
        AnomalyEvent.build(
            subject_id=config.patient_id,
            hadm_id=None,
            stay_id=None,
            modality=Modality.VIDEO,
            kind=d.kind,
            method=METHOD,
            signal=f"video:{d.kind}:{d.exercise}",
            start=config.recording_start + pd.Timedelta(seconds=d.start_s),
            end=config.recording_start + pd.Timedelta(seconds=d.end_s),
            severity=d.severity,
            score=d.score,
            description=d.description,
            evidence={**d.evidence, "exercicio": d.exercise,
                      "video_inicio_s": round(d.start_s, 1), "video_fim_s": round(d.end_s, 1)},
        )
        for d in deviations
    ]
