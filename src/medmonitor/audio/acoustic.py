"""Extração local de características acústicas de WAV PCM mono ou estéreo."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from medmonitor.audio.errors import AudioProviderError
from medmonitor.config.settings import AudioConfig

TARGET_SAMPLE_RATE = 16_000


def _load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise AudioProviderError(f"Não foi possível decodificar o áudio {path}: {exc}") from exc

    samples = np.mean(samples, axis=1)
    if samples.size == 0 or sample_rate <= 0:
        raise AudioProviderError(f"O arquivo de áudio está vazio ou inválido: {path}")
    if sample_rate != TARGET_SAMPLE_RATE:
        new_size = max(1, round(samples.size * TARGET_SAMPLE_RATE / sample_rate))
        old_times = np.arange(samples.size, dtype=np.float64) / sample_rate
        new_times = np.arange(new_size, dtype=np.float64) / TARGET_SAMPLE_RATE
        samples = np.interp(new_times, old_times, samples).astype(np.float32)
    return samples.astype(np.float32), TARGET_SAMPLE_RATE


def _frame_rms(samples: np.ndarray, frame_size: int) -> np.ndarray:
    count = math.ceil(samples.size / frame_size)
    padded = np.pad(samples, (0, count * frame_size - samples.size))
    frames = padded.reshape(count, frame_size)
    return np.sqrt(np.mean(np.square(frames), axis=1))


def _pitch_features(samples: np.ndarray, voiced: np.ndarray, frame_size: int, rate: int) -> tuple[float, ...]:
    pitches: list[float] = []
    periods: list[float] = []
    harmonics: list[float] = []
    window_size = max(frame_size, int(rate * 0.04))
    for index in np.flatnonzero(voiced):
        start = index * frame_size
        frame = samples[start : start + window_size]
        if frame.size < int(rate * 0.025):
            continue
        frame = (frame - np.mean(frame)) * np.hanning(frame.size)
        correlation = np.correlate(frame, frame, mode="full")[frame.size - 1 :]
        if correlation[0] <= 1e-10:
            continue
        min_lag, max_lag = int(rate / 400), min(int(rate / 60), correlation.size - 1)
        if max_lag <= min_lag:
            continue
        lag = min_lag + int(np.argmax(correlation[min_lag : max_lag + 1]))
        confidence = float(correlation[lag] / correlation[0])
        if confidence < 0.3:
            continue
        pitches.append(rate / lag)
        periods.append(float(lag))
        harmonics.append(10 * math.log10(max(confidence, 1e-6) / max(1 - confidence, 1e-6)))

    if not pitches:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    pitch_mean = float(np.mean(pitches))
    pitch_std = float(np.std(pitches))
    jitter = (
        float(np.mean(np.abs(np.diff(periods))) / np.mean(periods) * 100)
        if len(periods) > 1
        else 0.0
    )
    return pitch_mean, pitch_std, jitter, float(np.mean(harmonics)), float(len(pitches))


def _energy_peak_count(rms: np.ndarray, voiced: np.ndarray, frame_seconds: float) -> int:
    distance = max(1, round(0.12 / frame_seconds))
    threshold = max(float(np.max(rms, initial=0.0)) * 0.12, 0.008)
    peaks = [
        index
        for index in range(1, len(rms) - 1)
        if voiced[index]
        and rms[index] >= threshold
        and rms[index] >= rms[index - 1]
        and rms[index] > rms[index + 1]
    ]
    selected: list[int] = []
    for peak in peaks:
        if not selected or peak - selected[-1] >= distance:
            selected.append(peak)
        elif rms[peak] > rms[selected[-1]]:
            selected[-1] = peak
    return len(selected)


class LocalAcousticAnalyzer:
    name = "local_acoustic"

    def __init__(self, settings: AudioConfig):
        self.settings = settings

    def analyze(self, audio_path: str) -> dict[str, Any]:
        samples, sample_rate = _load_audio(audio_path)
        duration_s = samples.size / sample_rate
        frame_size = max(1, round(sample_rate * self.settings.frame_seconds))
        frame_seconds = frame_size / sample_rate
        rms = _frame_rms(samples, frame_size)
        voiced = rms >= self.settings.silence_rms
        voiced_ratio = float(np.mean(voiced))
        voiced_seconds = voiced_ratio * duration_s
        pause_runs = _runs(~voiced)
        pause_durations = [length * frame_seconds for _, length in pause_runs]
        pause_count = len(pause_runs)
        pause_total = sum(pause_durations)
        pause_ratio = pause_total / duration_s if duration_s else 1.0
        pitch_mean, pitch_std, jitter, hnr, pitch_frames = _pitch_features(
            samples, voiced, frame_size, sample_rate
        )
        voiced_rms = rms[voiced]
        mean_rms = float(np.mean(voiced_rms)) if voiced_rms.size else 0.0
        rms_changes = (
            np.abs(np.diff(voiced_rms)) / np.maximum(voiced_rms[:-1], 1e-6)
            if voiced_rms.size > 1
            else np.array([], dtype=np.float32)
        )
        shimmer = float(np.mean(rms_changes) * 100) if rms_changes.size else 0.0
        peak_count = _energy_peak_count(rms, voiced, frame_seconds)
        speech_rate = peak_count / voiced_seconds * 60 if voiced_seconds else 0.0
        intensity_relative_db = (
            20 * math.log10(max(mean_rms, 1e-9) / max(float(np.max(rms)), 1e-9))
            if np.max(rms, initial=0.0) > 0
            else -120.0
        )
        quality_low = (
            duration_s < self.settings.minimum_quality_seconds
            or voiced_seconds < self.settings.minimum_quality_seconds
            or mean_rms < self.settings.silence_rms
        )

        return {
            "sample_rate_hz": sample_rate,
            "duration_s": duration_s,
            "speech_duration_s": voiced_seconds,
            "mean_rms": mean_rms,
            "rms_std": float(np.std(voiced_rms)) if voiced_rms.size else 0.0,
            "voiced_ratio": voiced_ratio,
            "pause_count": pause_count,
            "pause_rate_per_min": pause_count / duration_s * 60 if duration_s else 0.0,
            "pause_total_s": pause_total,
            "pause_ratio": pause_ratio,
            "mean_pause_s": float(np.mean(pause_durations)) if pause_durations else 0.0,
            "longest_pause_s": max(pause_durations, default=0.0),
            "speech_rate_proxy_per_min": speech_rate,
            "f0_mean_hz": pitch_mean,
            "f0_std_hz": pitch_std,
            "jitter_percent": jitter,
            "shimmer_percent": shimmer,
            "hnr_db": hnr,
            "intensity_relative_db": intensity_relative_db,
            "quality_low": quality_low,
            "pitch_frames": int(pitch_frames),
        }


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(start), int(end - start)) for start, end in zip(starts, ends)]
