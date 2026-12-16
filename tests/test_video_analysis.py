import numpy as np

from medmonitor.config.settings import ExerciseSpec, VideoConfig
from medmonitor.video.analysis import analyze_exercise, find_repetitions
from medmonitor.video.pose import PoseFrame

CONFIG = VideoConfig()


def _poses(hip_angles, knee_angle=175, fps=12.5):
    """Poses sintéticas do lado esquerdo com os ângulos de quadril (ombro-quadril-joelho) e joelho pedidos."""
    poses = []
    for i, hip_angle in enumerate(hip_angles):
        landmarks = np.zeros((33, 3))
        hip = np.array([200.0, 200.0])
        shoulder = hip + (-100, 0)
        thigh = np.radians(180 - hip_angle)
        knee = hip + 100 * np.array([np.cos(thigh), -np.sin(thigh)])
        shank = thigh + np.radians(180 - knee_angle)
        ankle = knee + 100 * np.array([np.cos(shank), -np.sin(shank)])
        for index, point in ((11, shoulder), (23, hip), (25, knee), (27, ankle)):
            landmarks[index] = (*point, 1)
        poses.append(PoseFrame(i * 2, i / fps, landmarks))
    return poses


def _cycles(n, rest, peak, points=25):
    one = np.concatenate([np.linspace(rest, peak, points), np.linspace(peak, rest, points)])
    return np.concatenate([np.full(8, float(rest)), np.tile(one, n), np.full(8, float(rest))])


def _spec(**kwargs):
    return ExerciseSpec("X", "Teste", 0, 100, side="esquerda", **kwargs)


def test_bridge_counts_one_repetition_per_hip_rise():
    spec = _spec(kind="dynamic", joint="hip", rep_at="extension", min_amplitude_deg=25,
                 flexion_target_deg=145, extension_target_deg=160)
    result = analyze_exercise(spec, _poses(_cycles(4, rest=130, peak=175)), CONFIG)
    assert len(result.repetitions) == 4
    assert all(r.extension_deg > 165 and r.flexion_deg < 135 for r in result.repetitions)
    assert result.deviations == []


def test_bridge_that_does_not_rise_enough_is_flagged():
    spec = _spec(kind="dynamic", joint="hip", rep_at="extension", min_amplitude_deg=25,
                 flexion_target_deg=145, extension_target_deg=160)
    result = analyze_exercise(spec, _poses(_cycles(3, rest=110, peak=140)), CONFIG)
    assert {d.kind for d in result.deviations} == {"incomplete_extension"}


def test_static_knee_counts_leg_raises_by_the_hip():
    spec = _spec(kind="static", extension_target_deg=160, count_joint="hip", min_amplitude_deg=25)
    result = analyze_exercise(spec, _poses(_cycles(5, rest=130, peak=90), knee_angle=172), CONFIG)
    assert len(result.repetitions) == 5 and result.deviations == []


def test_partial_count_grows_as_poses_arrive():
    spec = _spec(kind="dynamic", joint="hip", flexion_target_deg=130, extension_target_deg=150)
    poses = _poses(_cycles(3, rest=175, peak=90))
    counts = [len(find_repetitions(spec, poses[:n], "esquerda", CONFIG)) for n in range(1, len(poses) + 1, 10)]
    assert counts == sorted(counts) and counts[0] == 0 and counts[-1] == 3
