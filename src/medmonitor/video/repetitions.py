"""Detecção de repetições (ciclos flexão/extensão) e pausas na série de um ângulo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from medmonitor.video.angles import AngleSeries


@dataclass(frozen=True)
class Repetition:
    number: int
    start_s: float  # extensão anterior à flexão
    bottom_s: float  # instante em que a repetição é contada (pico do movimento)
    end_s: float  # extensão posterior à flexão
    flexion_deg: float  # menor ângulo da repetição
    extension_deg: float  # maior ângulo entre o início e o fim da repetição
    amplitude_deg: float
    peak_velocity_deg_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class Pause:
    start_s: float
    end_s: float
    angle_deg: float  # ângulo médio durante a pausa

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def find_pivots(values: np.ndarray, threshold: float) -> list[tuple[int, str]]:
    """Extremos alternados (picos e vales) que diferem do anterior em pelo menos `threshold`."""
    n = len(values)
    if n < 2:
        return []
    pivots: list[tuple[int, str]] = []
    max_i = min_i = 0
    direction = 0  # -1 procurando vale, +1 procurando pico, 0 indefinido
    for i in range(1, n):
        if values[i] > values[max_i]:
            max_i = i
        if values[i] < values[min_i]:
            min_i = i
        if direction >= 0 and values[max_i] - values[i] >= threshold:
            pivots.append((max_i, "peak"))
            direction, max_i, min_i = -1, i, i
        elif direction <= 0 and values[i] - values[min_i] >= threshold:
            pivots.append((min_i, "valley"))
            direction, max_i, min_i = 1, i, i
    last = pivots[-1][0] if pivots else 0
    if direction == 1 and values[max_i] - values[last] >= threshold:
        pivots.append((max_i, "peak"))
    elif direction == -1 and values[last] - values[min_i] >= threshold:
        pivots.append((min_i, "valley"))
    return pivots


def detect_repetitions(series: AngleSeries, min_amplitude_deg: float, at: str = "flexion") -> list[Repetition]:
    """Cada pico do movimento com amplitude >= mínimo em relação aos vizinhos é uma repetição.

    `at="flexion"` conta os vales do ângulo (ex.: agachamento); `at="extension"` conta os picos (ex.: ponte).
    """
    wanted = "valley" if at == "flexion" else "peak"
    valid = ~np.isnan(series.angle_deg)
    times, angles = series.times_s[valid], series.angle_deg[valid]
    velocity = series.velocity_deg_s[valid]
    pivots = find_pivots(angles, min_amplitude_deg)

    repetitions: list[Repetition] = []
    for k, (index, kind) in enumerate(pivots):
        if kind != wanted:
            continue
        before = pivots[k - 1][0] if k > 0 else 0
        after = pivots[k + 1][0] if k + 1 < len(pivots) else len(angles) - 1
        if wanted == "valley":
            flexion = float(angles[index])
            extension = float(max(angles[before], angles[after]))
        else:
            flexion = float(min(angles[before], angles[after]))
            extension = float(angles[index])
        if any(times[before] < jump <= times[after] for jump in series.jumps_s):
            continue  # corte de câmera no meio: parte do movimento foi editada
        window = slice(before, after + 1)
        speeds = np.abs(velocity[window])
        repetitions.append(
            Repetition(
                number=len(repetitions) + 1,
                start_s=float(times[before]),
                bottom_s=float(times[index]),
                end_s=float(times[after]),
                flexion_deg=flexion,
                extension_deg=extension,
                amplitude_deg=extension - flexion,
                peak_velocity_deg_s=float(np.nanmax(speeds)) if np.any(~np.isnan(speeds)) else 0.0,
            )
        )
    return repetitions


def detect_pauses(series: AngleSeries, tolerance_deg: float, min_seconds: float) -> list[Pause]:
    """Trechos em que o ângulo fica dentro de `tolerance_deg` por pelo menos `min_seconds`."""
    times, angles = series.times_s, series.angle_deg
    pauses: list[Pause] = []
    n, i = len(times), 0
    while i < n:
        if np.isnan(angles[i]):
            i += 1
            continue
        low = high = angles[i]
        j = i
        while j + 1 < n and not np.isnan(angles[j + 1]):
            low, high = min(low, angles[j + 1]), max(high, angles[j + 1])
            if high - low > tolerance_deg:
                break
            j += 1
        if times[j] - times[i] >= min_seconds:
            pauses.append(Pause(float(times[i]), float(times[j]), float(np.mean(angles[i : j + 1]))))
            i = j + 1
        else:
            i += 1
    return pauses
