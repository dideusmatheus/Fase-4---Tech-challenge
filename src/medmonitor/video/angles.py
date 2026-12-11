"""Ângulo do joelho (quadril-joelho-tornozelo), suavização e velocidade angular."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from medmonitor.video.pose import LEG_JOINTS, PoseFrame


@dataclass(frozen=True)
class AngleSeries:
    """Série temporal do ângulo do joelho. NaN = perna não visível naquele quadro."""

    side: str
    times_s: np.ndarray
    raw_deg: np.ndarray
    angle_deg: np.ndarray  # suavizado
    velocity_deg_s: np.ndarray  # derivada do ângulo suavizado (sinal: + = estendendo)

    def __len__(self) -> int:
        return len(self.times_s)

    @property
    def valid_fraction(self) -> float:
        return float(np.mean(~np.isnan(self.angle_deg))) if len(self) else 0.0


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ângulo interno em `b` (graus, 0 a 180) formado pelos pontos a-b-c."""
    ba, bc = np.asarray(a, float) - b, np.asarray(c, float) - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        return float("nan")
    cosine = np.clip(np.dot(ba, bc) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def leg_visibility(poses: Sequence[PoseFrame], side: str, min_visibility: float) -> float:
    """Fração dos quadros em que quadril, joelho e tornozelo do lado estão visíveis."""
    joints = list(LEG_JOINTS[side])
    visible = [
        p.landmarks is not None and bool(np.all(p.landmarks[joints, 2] >= min_visibility))
        for p in poses
    ]
    return float(np.mean(visible)) if visible else 0.0


def choose_side(poses: Sequence[PoseFrame], min_visibility: float) -> str:
    """Escolhe a perna mais visível (no vídeo de lado, só uma aparece por inteiro)."""
    return max(LEG_JOINTS, key=lambda side: leg_visibility(poses, side, min_visibility))


def build_angle_series(
    poses: Sequence[PoseFrame], side: str, min_visibility: float = 0.5, smoothing_window: int = 5
) -> AngleSeries:
    hip, knee, ankle = LEG_JOINTS[side]
    times = np.array([p.time_s for p in poses], dtype=float)
    raw = np.full(len(poses), np.nan)
    for i, pose in enumerate(poses):
        if pose.landmarks is None or np.any(pose.landmarks[[hip, knee, ankle], 2] < min_visibility):
            continue
        xy = pose.landmarks[:, :2]
        raw[i] = joint_angle(xy[hip], xy[knee], xy[ankle])

    median = pd.Series(raw).rolling(smoothing_window, center=True, min_periods=1).median()
    smooth = np.where(np.isnan(raw), np.nan, median.to_numpy())  # não inventa ângulo sem perna visível
    velocity = _derivative(times, smooth)
    return AngleSeries(side, times, raw, smooth, velocity)


def _derivative(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    if len(times) < 2:
        return np.full(len(times), np.nan)
    return np.gradient(values, times)
