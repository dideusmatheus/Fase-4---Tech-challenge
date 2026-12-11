"""Cadeia completa do vídeo (poses -> ângulos -> repetições -> desvios -> alertas)."""

import numpy as np
import pytest

from medmonitor.alerts.engine import AlertEngine
from medmonitor.config.settings import PROJECT_ROOT, AlertConfig, ExerciseSpec, Settings
from medmonitor.core.models import Modality
from medmonitor.video.angles import build_angle_series, choose_side
from medmonitor.video.deviations import evaluate_exercise
from medmonitor.video.events import to_events
from medmonitor.video.pose import PoseFrame
from medmonitor.video.repetitions import detect_pauses, detect_repetitions

SPEC = ExerciseSpec("A", "Teste", 0, 60, "dynamic", flexion_target_deg=110, extension_target_deg=165)


def _poses(knee_angles, fps=12.5):
    """Poses sintéticas da perna direita (quadril-joelho-tornozelo) para cada ângulo pedido."""
    poses = []
    for i, angle in enumerate(knee_angles):
        landmarks = np.zeros((33, 3))
        rad = np.radians(180 - angle)
        landmarks[24] = (0, 0, 1)
        landmarks[26] = (100, 0, 1)
        landmarks[28] = (100 + 100 * np.cos(rad), 100 * np.sin(rad), 1)
        poses.append(PoseFrame(i * 2, i / fps, landmarks))
    return poses


def _run(knee_angles):
    settings = Settings()
    cfg = settings.video
    poses = _poses(knee_angles)
    series = build_angle_series(poses, choose_side(poses, cfg.min_visibility), cfg.min_visibility, cfg.smoothing_window)
    reps = detect_repetitions(series, cfg.min_rep_amplitude_deg)
    pauses = detect_pauses(series, cfg.pause_tolerance_deg, cfg.min_pause_seconds)
    deviations = evaluate_exercise(SPEC, series, reps, pauses, cfg)
    return reps, deviations, AlertEngine(AlertConfig(), []).build_alerts(to_events(deviations, cfg))


def _cycles(lows, high=175, points=25):
    parts = [np.full(8, float(high))]
    for low in lows:
        parts += [np.linspace(high, low, points), np.linspace(low, high, points)]
    return np.concatenate(parts + [np.full(8, float(high))])


def test_healthy_session_generates_no_alert():
    reps, deviations, result = _run(_cycles([60, 62, 58, 61, 60]))
    assert len(reps) == 5 and deviations == [] and result.alerts == []


def test_tiring_patient_generates_a_video_alert_for_physiotherapy():
    reps, deviations, result = _run(_cycles([60, 65, 80, 95, 105]))
    assert len(reps) == 5
    assert "fatigue" in {d.kind for d in deviations}
    alert = next(a for a in result.alerts if a.event.kind == "fatigue")
    assert alert.event.modality == Modality.VIDEO and "Fisioterapia" in alert.recipients


def test_shallow_flexion_generates_alert():
    _, deviations, result = _run(_cycles([60, 130, 60]))
    assert any(d.kind == "low_flexion" for d in deviations)
    assert any(a.event.kind == "low_flexion" for a in result.alerts)


REAL_VIDEO = PROJECT_ROOT / "data" / "videos" / "exercicio.mp4"
REAL_MODEL = PROJECT_ROOT / "data" / "models" / "pose_landmarker_full.task"


@pytest.mark.skipif(not (REAL_VIDEO.exists() and REAL_MODEL.exists()), reason="vídeo/modelo local ausente")
def test_real_video_exercise_a_has_about_six_repetitions():
    from medmonitor.video.pose import PoseEstimator
    from medmonitor.video.reader import iter_frames

    cfg = Settings().video
    with PoseEstimator(REAL_MODEL, cfg.min_visibility, cfg.min_brightness, cfg.out_of_frame_margin) as estimator:
        poses = list(estimator.estimate_all(iter_frames(REAL_VIDEO, 75, 115, cfg.frame_stride)))
    series = build_angle_series(poses, choose_side(poses, cfg.min_visibility), cfg.min_visibility, cfg.smoothing_window)
    reps = detect_repetitions(series, cfg.min_rep_amplitude_deg)
    assert len(reps) == 6
    assert all(r.extension_deg > 165 and r.flexion_deg < 110 for r in reps)
