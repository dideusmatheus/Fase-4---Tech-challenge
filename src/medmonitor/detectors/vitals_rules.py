"""Detector 1 de sinais vitais: faixas clínicas (regras explicáveis e determinísticas)."""

from __future__ import annotations

import pandas as pd

from medmonitor.config.settings import SignalSpec, VitalsConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity
from medmonitor.core.stats import assign_episodes

_DIRECTION_LABEL = {"low": "baixa", "high": "alta"}


class ClinicalRangeDetector(AnomalyDetector):
    """Marca leituras fora das faixas clínicas e as agrupa em episódios.

    A severidade depende da persistência, pois uma leitura horária isolada costuma
    ser ruído/artefato:
      limiar de alerta : 1 leitura = BAIXA, 2 = MÉDIA, >= `persistence_points` = ALTA
      limiar crítico   : 1 leitura = ALTA (confirmar), >= 2 = CRÍTICA
    """

    name = "clinical_range"
    title = "Faixas clínicas (regras por sinal)"
    modality = Modality.VITALS

    def __init__(self, config: VitalsConfig) -> None:
        self.config = config

    def detect(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        events: list[AnomalyEvent] = []
        for spec in self.config.signals.values():
            signal_df = data.loc[data["signal"] == spec.name]
            for direction in ("low", "high"):
                events += self._detect_direction(signal_df, spec, direction)
        return events

    def _detect_direction(
        self, df: pd.DataFrame, spec: SignalSpec, direction: str
    ) -> list[AnomalyEvent]:
        warn, crit = (
            (spec.warn_low, spec.crit_low) if direction == "low" else (spec.warn_high, spec.crit_high)
        )
        if warn is None or crit is None or df.empty:
            return []

        values = df["value"]
        if direction == "low":
            level = (values < warn).astype(int) + (values < crit).astype(int)
        else:
            level = (values > warn).astype(int) + (values > crit).astype(int)
        flagged = df.assign(level=level).loc[level > 0]
        if flagged.empty:
            return []

        flagged = assign_episodes(flagged, ["stay_id"], "time", self.config.episode_gap)
        events = []
        for _, ep in flagged.groupby("episode", sort=False):
            n_points = len(ep)
            n_critical = int((ep["level"] == 2).sum())
            top_level = 2 if n_critical else 1
            extreme = ep["value"].min() if direction == "low" else ep["value"].max()
            severity = self._severity(n_critical, n_points)
            readings = (
                f"{n_critical} crítica(s) de {n_points} alterada(s)"
                if n_critical
                else f"{n_points} leitura(s) alterada(s)"
            )
            first = ep.iloc[0]
            events.append(
                AnomalyEvent.build(
                    subject_id=first["subject_id"],
                    hadm_id=first["hadm_id"],
                    stay_id=first["stay_id"],
                    modality=self.modality,
                    kind=f"{spec.name}_{direction}",
                    method=self.name,
                    signal=spec.name,
                    start=ep["time"].min(),
                    end=ep["time"].max(),
                    severity=severity,
                    score=float(top_level),
                    description=(
                        f"{spec.label} {_DIRECTION_LABEL[direction]}: {extreme:g} {spec.unit} "
                        f"({readings}; limiar {'crítico' if top_level == 2 else 'de alerta'} "
                        f"{crit if top_level == 2 else warn:g})"
                    ),
                    evidence={
                        "extreme_value": float(extreme),
                        "n_points": n_points,
                        "n_critical": n_critical,
                        "threshold": float(crit if top_level == 2 else warn),
                    },
                )
            )
        return events

    def _severity(self, n_critical: int, n_points: int) -> Severity:
        """`n_critical` conta só as leituras no limiar crítico; `n_points`, todas as alteradas."""
        if n_critical >= 2:
            return Severity.CRITICAL
        if n_critical == 1:
            return Severity.HIGH
        if n_points >= self.config.persistence_points:
            return Severity.HIGH
        return Severity.MEDIUM if n_points == 2 else Severity.LOW
