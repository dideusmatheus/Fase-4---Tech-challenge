"""Regras clínicas simples que transformam ângulos, repetições e pausas em desvios."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from medmonitor.config.settings import ExerciseSpec, VideoConfig
from medmonitor.core.models import Severity
from medmonitor.video.angles import AngleSeries
from medmonitor.video.objects import Absence
from medmonitor.video.pose import JOINT_NAMES
from medmonitor.video.repetitions import Pause, Repetition


@dataclass(frozen=True)
class Deviation:
    """Desvio em relação ao padrão esperado, em segundos de vídeo."""

    kind: str
    exercise: str  # chave do exercício ("A", "B", "C") ou "cena"
    start_s: float
    end_s: float
    severity: Severity
    score: float
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)


def evaluate_exercise(
    spec: ExerciseSpec,
    series: AngleSeries,
    repetitions: list[Repetition],
    pauses: list[Pause],
    config: VideoConfig,
) -> list[Deviation]:
    if spec.kind == "static":
        return _lost_extension(spec, series, config)
    deviations: list[Deviation] = []
    if not repetitions:
        deviations.append(_no_repetitions(spec, series))
        return deviations
    deviations += _flexion_range(spec, repetitions)
    deviations += _extension_range(spec, repetitions, config)
    deviations += _abrupt_movement(spec, repetitions, config)
    deviations += _long_pauses(spec, pauses, config)
    deviations += _fatigue(spec, repetitions, config)
    return sorted(deviations, key=lambda d: d.start_s)


def evaluate_scene(absences: list[Absence]) -> list[Deviation]:
    return [
        Deviation(
            kind="patient_absent",
            exercise="cena",
            start_s=a.start_s,
            end_s=a.end_s,
            severity=Severity.HIGH,
            score=a.duration_s,
            description=f"Paciente fora de cena por {a.duration_s:.0f} s (sem monitoramento visual)",
            evidence={"duracao_s": round(a.duration_s, 1)},
        )
        for a in absences
    ]


# ---------------------------------------------------------------------------- regras
def _no_repetitions(spec: ExerciseSpec, series: AngleSeries) -> Deviation:
    start = float(series.times_s[0]) if len(series) else spec.start_s
    end = float(series.times_s[-1]) if len(series) else spec.end_s
    return Deviation(
        kind="no_repetitions",
        exercise=spec.key,
        start_s=start,
        end_s=end,
        severity=Severity.HIGH,
        score=0.0,
        description=f"Exercício {spec.key}: nenhuma repetição detectada",
        evidence={"validos": round(series.valid_fraction, 2)},
    )


def _flexion_range(spec: ExerciseSpec, repetitions: list[Repetition]) -> list[Deviation]:
    """A flexão deve chegar até o alvo (ângulo menor = mais flexionado)."""
    out = []
    for rep in repetitions:
        deficit = rep.flexion_deg - spec.flexion_target_deg
        if deficit <= 0:
            continue
        severity = Severity.LOW if deficit <= 5 else Severity.HIGH if deficit > 30 else Severity.MEDIUM
        out.append(
            Deviation(
                kind="low_flexion",
                exercise=spec.key,
                start_s=rep.start_s,
                end_s=rep.end_s,
                severity=severity,
                score=deficit,
                description=(
                    f"Exercício {spec.key}, repetição {rep.number}: flexão de {rep.flexion_deg:.0f}° "
                    f"(esperado até {spec.flexion_target_deg:.0f}°)"
                ),
                evidence={"repeticao": rep.number, "flexao_deg": round(rep.flexion_deg, 1),
                          "alvo_deg": spec.flexion_target_deg},
            )
        )
    return out


def _extension_range(
    spec: ExerciseSpec, repetitions: list[Repetition], config: VideoConfig
) -> list[Deviation]:
    """A extensão deve voltar perto do alvo; faltar muito indica esforço incompleto."""
    out = []
    for rep in repetitions:
        deficit = spec.extension_target_deg - rep.extension_deg
        if deficit <= 0:
            continue
        severity = Severity.LOW if deficit <= config.extension_tolerance_deg else Severity.MEDIUM
        out.append(
            Deviation(
                kind="incomplete_extension",
                exercise=spec.key,
                start_s=rep.start_s,
                end_s=rep.end_s,
                severity=severity,
                score=deficit,
                description=(
                    f"Exercício {spec.key}, repetição {rep.number}: extensão de {rep.extension_deg:.0f}° "
                    f"(esperado a partir de {spec.extension_target_deg:.0f}°)"
                ),
                evidence={"repeticao": rep.number, "extensao_deg": round(rep.extension_deg, 1),
                          "alvo_deg": spec.extension_target_deg},
            )
        )
    return out


def _abrupt_movement(
    spec: ExerciseSpec, repetitions: list[Repetition], config: VideoConfig
) -> list[Deviation]:
    out = []
    limit = config.max_angular_velocity_deg_s
    for rep in repetitions:
        if rep.peak_velocity_deg_s <= limit:
            continue
        ratio = rep.peak_velocity_deg_s / limit
        out.append(
            Deviation(
                kind="abrupt_movement",
                exercise=spec.key,
                start_s=rep.start_s,
                end_s=rep.end_s,
                severity=Severity.HIGH if ratio >= 1.5 else Severity.MEDIUM,
                score=ratio,
                description=(
                    f"Exercício {spec.key}, repetição {rep.number}: movimento brusco "
                    f"({rep.peak_velocity_deg_s:.0f}°/s, limite {limit:.0f}°/s)"
                ),
                evidence={"repeticao": rep.number, "vel_max_deg_s": round(rep.peak_velocity_deg_s, 1)},
            )
        )
    return out


def _long_pauses(spec: ExerciseSpec, pauses: list[Pause], config: VideoConfig) -> list[Deviation]:
    out = []
    limit = config.max_pause_seconds
    for pause in pauses:
        if pause.duration_s <= limit:
            continue
        out.append(
            Deviation(
                kind="long_pause",
                exercise=spec.key,
                start_s=pause.start_s,
                end_s=pause.end_s,
                severity=Severity.HIGH if pause.duration_s > 2 * limit else Severity.MEDIUM,
                score=pause.duration_s / limit,
                description=(
                    f"Exercício {spec.key}: pausa de {pause.duration_s:.0f} s com o {JOINT_NAMES[spec.joint]} parado "
                    f"em {pause.angle_deg:.0f}° (limite {limit:.0f} s)"
                ),
                evidence={"duracao_s": round(pause.duration_s, 1), "angulo_deg": round(pause.angle_deg, 1)},
            )
        )
    return out


def _fatigue(spec: ExerciseSpec, repetitions: list[Repetition], config: VideoConfig) -> list[Deviation]:
    """Fadiga: a amplitude das últimas repetições cai em relação às primeiras."""
    n = len(repetitions)
    if n < config.min_reps_for_fatigue:
        return []
    group = max(1, int(np.ceil(n / 3)))
    first = float(np.mean([r.amplitude_deg for r in repetitions[:group]]))
    last = float(np.mean([r.amplitude_deg for r in repetitions[-group:]]))
    drop = 1 - last / first if first else 0.0
    if drop < config.fatigue_amplitude_drop:
        return []
    return [
        Deviation(
            kind="fatigue",
            exercise=spec.key,
            start_s=repetitions[-group].start_s,
            end_s=repetitions[-1].end_s,
            severity=Severity.HIGH if drop >= 0.35 else Severity.MEDIUM,
            score=drop,
            description=(
                f"Exercício {spec.key}: sinal de fadiga, amplitude caiu {drop:.0%} "
                f"({first:.0f}° nas primeiras para {last:.0f}° nas últimas repetições)"
            ),
            evidence={"queda": round(drop, 3), "amplitude_inicial_deg": round(first, 1),
                      "amplitude_final_deg": round(last, 1), "repeticoes": n},
        )
    ]


def _lost_extension(spec: ExerciseSpec, series: AngleSeries, config: VideoConfig) -> list[Deviation]:
    """Exercício estático: o joelho deve permanecer estendido."""
    limit = spec.extension_target_deg - config.static_extension_tolerance_deg
    times, angles = series.times_s, series.angle_deg
    below = np.where(np.isnan(angles), False, angles < limit)
    out: list[Deviation] = []
    i, n = 0, len(times)
    while i < n:
        if not below[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and below[j + 1]:
            j += 1
        duration = float(times[j] - times[i])
        if duration >= config.static_break_seconds:
            lowest = float(np.nanmin(angles[i : j + 1]))
            out.append(
                Deviation(
                    kind="lost_extension",
                    exercise=spec.key,
                    start_s=float(times[i]),
                    end_s=float(times[j]),
                    severity=Severity.HIGH if lowest < limit - 30 else Severity.MEDIUM,
                    score=limit - lowest,
                    description=(
                        f"Exercício {spec.key}: joelho saiu da extensão por {duration:.1f} s "
                        f"(mínimo {lowest:.0f}°, esperado a partir de {limit:.0f}°)"
                    ),
                    evidence={"duracao_s": round(duration, 1), "minimo_deg": round(lowest, 1)},
                )
            )
        i = j + 1
    return out
