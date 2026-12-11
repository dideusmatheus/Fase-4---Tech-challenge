import numpy as np
import pytest

from medmonitor.video.angles import AngleSeries
from medmonitor.video.repetitions import detect_pauses, detect_repetitions, find_pivots


def _series(angles, step=0.1):
    angles = np.asarray(angles, dtype=float)
    times = np.arange(len(angles)) * step
    return AngleSeries("direita", times, angles, angles, np.gradient(angles, times))


def _cycles(n, low=60, high=170, points=20):
    one = np.concatenate([np.linspace(high, low, points), np.linspace(low, high, points)])
    return np.concatenate([[high] * 5, np.tile(one, n), [high] * 5])


def test_counts_repetitions_and_measures_amplitude():
    reps = detect_repetitions(_series(_cycles(4)), min_amplitude_deg=25)
    assert len(reps) == 4
    assert all(r.flexion_deg == pytest.approx(60) for r in reps)
    assert all(r.amplitude_deg == pytest.approx(110) for r in reps)
    assert [r.number for r in reps] == [1, 2, 3, 4]


def test_small_oscillations_are_not_repetitions():
    wobble = 170 + 3 * np.sin(np.linspace(0, 20, 200))
    assert detect_repetitions(_series(wobble), min_amplitude_deg=25) == []


def test_decreasing_amplitude_is_reflected_in_repetitions():
    angles = np.concatenate([_cycles(1, low=50), _cycles(1, low=80), _cycles(1, low=110)])
    amplitudes = [r.amplitude_deg for r in detect_repetitions(_series(angles), 25)]
    assert amplitudes == sorted(amplitudes, reverse=True)


def test_find_pivots_alternates_peaks_and_valleys():
    kinds = [kind for _, kind in find_pivots(_cycles(3), 25)]
    assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))


def test_pause_detected_when_angle_is_still():
    angles = np.concatenate([np.linspace(170, 60, 20), np.full(60, 60.0), np.linspace(60, 170, 20)])
    pauses = detect_pauses(_series(angles), tolerance_deg=6, min_seconds=2)
    assert len(pauses) == 1
    assert pauses[0].duration_s == pytest.approx(5.9, abs=0.6)
    assert pauses[0].angle_deg == pytest.approx(60, abs=1)


def test_no_pause_during_continuous_motion():
    assert detect_pauses(_series(_cycles(3)[5:-5]), tolerance_deg=6, min_seconds=2) == []
