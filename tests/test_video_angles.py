import numpy as np
import pytest

from medmonitor.video.angles import build_angle_series, choose_side, joint_angle
from medmonitor.video.pose import PoseFrame


def _pose(index, time_s, knee_angle_deg, side="direita", visible=True):
    """Pose sintética: quadril na origem, coxa de 100 px, canela formando o ângulo dado no joelho."""
    landmarks = np.zeros((33, 3))
    hip, knee, ankle = (24, 26, 28) if side == "direita" else (23, 25, 27)
    landmarks[hip] = (0, 0, 1)
    landmarks[knee] = (100, 0, 1)
    rad = np.radians(180 - knee_angle_deg)  # 180 = perna esticada, canela em linha com a coxa
    landmarks[ankle] = (100 + 100 * np.cos(rad), 100 * np.sin(rad), 1)
    if not visible:
        landmarks[[hip, knee, ankle], 2] = 0.1
    return PoseFrame(index, time_s, landmarks)


def test_joint_angle_known_values():
    assert joint_angle([0, 0], [1, 0], [2, 0]) == pytest.approx(180)
    assert joint_angle([0, 1], [0, 0], [1, 0]) == pytest.approx(90)
    assert np.isnan(joint_angle([0, 0], [0, 0], [1, 0]))


def test_series_recovers_synthetic_angle():
    poses = [_pose(i, i * 0.1, a) for i, a in enumerate([170, 140, 110, 90, 110, 140, 170])]
    series = build_angle_series(poses, "direita", smoothing_window=1)
    assert series.raw_deg == pytest.approx([170, 140, 110, 90, 110, 140, 170], abs=0.01)
    assert series.velocity_deg_s[1] < 0 < series.velocity_deg_s[-2]  # flexionando, depois estendendo


def test_invisible_frames_stay_nan():
    poses = [_pose(0, 0.0, 150), _pose(1, 0.1, 150, visible=False), _pose(2, 0.2, 150)]
    series = build_angle_series(poses, "direita", min_visibility=0.5)
    assert np.isnan(series.angle_deg[1])
    assert series.valid_fraction == pytest.approx(2 / 3)


def test_choose_side_picks_the_visible_leg():
    poses = [_pose(i, i * 0.1, 150, side="esquerda") for i in range(5)]
    assert choose_side(poses, 0.5) == "esquerda"
