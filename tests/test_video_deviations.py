import numpy as np
import pytest

from medmonitor.config.settings import ExerciseSpec, VideoConfig
from medmonitor.core.models import Severity
from medmonitor.video.angles import AngleSeries
from medmonitor.video.deviations import evaluate_exercise, evaluate_scene
from medmonitor.video.objects import Absence
from medmonitor.video.repetitions import Pause, Repetition

CONFIG = VideoConfig()
DYNAMIC = ExerciseSpec("A", "teste", 0, 60, "dynamic", flexion_target_deg=110, extension_target_deg=165)
STATIC = ExerciseSpec("B", "teste", 0, 60, "static", extension_target_deg=165)


def _rep(n, flexion=60.0, extension=175.0, velocity=100.0):
    return Repetition(n, n * 5.0, n * 5.0 + 2, n * 5.0 + 4, flexion, extension, extension - flexion, velocity)


def _series(angles, step=0.5):
    angles = np.asarray(angles, dtype=float)
    times = np.arange(len(angles)) * step
    return AngleSeries("direita", times, angles, angles, np.gradient(angles, times))


def _kinds(deviations):
    return {d.kind for d in deviations}


def test_healthy_exercise_has_no_deviation():
    reps = [_rep(i) for i in range(1, 6)]
    assert evaluate_exercise(DYNAMIC, _series([170] * 10), reps, [], CONFIG) == []


def test_insufficient_flexion_is_flagged_with_severity_by_deficit():
    reps = [_rep(1, flexion=114), _rep(2, flexion=125), _rep(3, flexion=150)]
    result = [d for d in evaluate_exercise(DYNAMIC, _series([170] * 10), reps, [], CONFIG) if d.kind == "low_flexion"]
    assert [d.severity for d in result] == [Severity.LOW, Severity.MEDIUM, Severity.HIGH]


def test_incomplete_extension_is_flagged():
    reps = [_rep(1, extension=140)]
    assert "incomplete_extension" in _kinds(evaluate_exercise(DYNAMIC, _series([170] * 10), reps, [], CONFIG))


def test_abrupt_movement_is_flagged():
    reps = [_rep(1, velocity=CONFIG.max_angular_velocity_deg_s * 2)]
    result = evaluate_exercise(DYNAMIC, _series([170] * 10), reps, [], CONFIG)
    assert result[0].kind == "abrupt_movement" and result[0].severity == Severity.HIGH


def test_long_pause_only_above_limit():
    short, long_ = Pause(0, 5, 170), Pause(10, 30, 170)
    result = evaluate_exercise(DYNAMIC, _series([170] * 10), [_rep(1)], [short, long_], CONFIG)
    pauses = [d for d in result if d.kind == "long_pause"]
    assert len(pauses) == 1 and pauses[0].severity == Severity.HIGH


def test_fatigue_when_amplitude_drops():
    reps = [_rep(1, flexion=50), _rep(2, flexion=55), _rep(3, flexion=90), _rep(4, flexion=100), _rep(5, flexion=105)]
    fatigue = [d for d in evaluate_exercise(DYNAMIC, _series([170] * 10), reps, [], CONFIG) if d.kind == "fatigue"]
    assert len(fatigue) == 1 and fatigue[0].score >= CONFIG.fatigue_amplitude_drop


def test_no_fatigue_with_constant_amplitude_or_few_repetitions():
    assert "fatigue" not in _kinds(evaluate_exercise(DYNAMIC, _series([170] * 10), [_rep(i) for i in range(1, 6)], [], CONFIG))
    assert "fatigue" not in _kinds(evaluate_exercise(DYNAMIC, _series([170] * 10), [_rep(1), _rep(2, flexion=100)], [], CONFIG))


def test_no_repetitions_is_high_severity():
    result = evaluate_exercise(DYNAMIC, _series([170] * 10), [], [], CONFIG)
    assert result[0].kind == "no_repetitions" and result[0].severity == Severity.HIGH


def test_static_exercise_flags_sustained_loss_of_extension_only():
    brief = np.r_[[175] * 6, [120] * 2, [175] * 6]  # 1 s abaixo: tolera
    sustained = np.r_[[175] * 6, [120] * 8, [175] * 6]  # 4 s abaixo: desvio
    assert evaluate_exercise(STATIC, _series(brief), [], [], CONFIG) == []
    result = evaluate_exercise(STATIC, _series(sustained), [], [], CONFIG)
    assert [d.kind for d in result] == ["lost_extension"]
    assert result[0].start_s == pytest.approx(3.0)


def test_patient_absent_is_high():
    result = evaluate_scene([Absence(10, 20)])
    assert result[0].kind == "patient_absent" and result[0].severity == Severity.HIGH
