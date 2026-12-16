"""Análise de um exercício a partir das poses: ângulos, repetições, pausas e desvios.

Usada pela pipeline (resultado final) e pelo contador ao vivo, para os números baterem.
"""

from __future__ import annotations

from collections.abc import Sequence

from medmonitor.config.settings import ExerciseSpec, VideoConfig
from medmonitor.video.angles import AngleSeries, build_angle_series, choose_side
from medmonitor.video.deviations import evaluate_exercise
from medmonitor.video.pose import PoseFrame
from medmonitor.video.repetitions import Repetition, detect_pauses, detect_repetitions
from medmonitor.video.results import ExerciseResult


def _series(spec: ExerciseSpec, poses: Sequence[PoseFrame], side: str, joint: str, config: VideoConfig) -> AngleSeries:
    return build_angle_series(
        poses, side, config.min_visibility, config.smoothing_window, config.cut_jump_deg, joint
    )


def find_repetitions(
    spec: ExerciseSpec, poses: Sequence[PoseFrame], side: str, config: VideoConfig
) -> list[Repetition]:
    """Repetições medidas na articulação de contagem (pode ser diferente da avaliada)."""
    joint = spec.count_joint or spec.joint
    if spec.kind != "dynamic" and spec.count_joint is None:
        return []  # estático sem movimento para contar
    minimum = spec.min_amplitude_deg or config.min_rep_amplitude_deg
    return detect_repetitions(_series(spec, poses, side, joint, config), minimum, spec.rep_at)


def analyze_exercise(spec: ExerciseSpec, poses: list[PoseFrame], config: VideoConfig) -> ExerciseResult:
    side = spec.side or choose_side(poses, config.min_visibility, spec.joint)
    series = _series(spec, poses, side, spec.joint, config)
    repetitions = find_repetitions(spec, poses, side, config)
    pauses = (
        detect_pauses(series, config.pause_tolerance_deg, config.min_pause_seconds)
        if spec.kind == "dynamic"
        else []
    )
    deviations = evaluate_exercise(spec, series, repetitions, pauses, config)
    return ExerciseResult(spec, side, poses, series, repetitions, pauses, deviations)
