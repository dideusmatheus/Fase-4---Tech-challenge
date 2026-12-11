"""Resultado da análise de um exercício, compartilhado por anotação, relatório e pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from medmonitor.config.settings import ExerciseSpec
from medmonitor.video.angles import AngleSeries
from medmonitor.video.deviations import Deviation
from medmonitor.video.pose import PoseFrame
from medmonitor.video.repetitions import Pause, Repetition


@dataclass(frozen=True)
class ExerciseResult:
    spec: ExerciseSpec
    side: str
    poses: list[PoseFrame]
    series: AngleSeries
    repetitions: list[Repetition]
    pauses: list[Pause]
    deviations: list[Deviation]
