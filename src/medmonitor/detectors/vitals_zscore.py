"""Detector 2 de sinais vitais: mudança abrupta em relação à linha de base do próprio paciente."""

from __future__ import annotations

import pandas as pd

from medmonitor.config.settings import VitalsConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity
from medmonitor.core.stats import assign_episodes, rolling_robust_zscore


class RobustZScoreDetector(AnomalyDetector):
    """Z-score robusto (mediana/MAD) sobre janela deslizante *passada* de cada paciente.

    Captura desvios que ainda estão dentro da faixa clínica mas fogem do padrão
    individual (ex.: FC de 70 para 115 em poucas horas).
    """

    name = "robust_zscore"
    title = "Mudança brusca vs. linha de base do paciente"
    modality = Modality.VITALS

    def __init__(self, config: VitalsConfig) -> None:
        self.config = config

    def detect(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        scored = []
        for (_, signal), group in data.groupby(["stay_id", "signal"], sort=False):
            group = group.sort_values("time")
            z = rolling_robust_zscore(
                group["value"].reset_index(drop=True),
                window=cfg.zscore_window,
                min_periods=cfg.zscore_min_periods,
                min_scale=cfg.signals[signal].min_scale,
            )
            scored.append(group.assign(z=z.to_numpy()))
        if not scored:
            return []

        scored_df = pd.concat(scored)
        flagged = scored_df.loc[scored_df["z"].abs() >= cfg.zscore_threshold].copy()
        if flagged.empty:
            return []
        flagged["direction"] = flagged["z"].map(lambda z: "high" if z > 0 else "low")
        flagged["abs_z"] = flagged["z"].abs()

        flagged = assign_episodes(
            flagged, ["stay_id", "signal", "direction"], "time", cfg.episode_gap
        )
        events = []
        for _, ep in flagged.groupby("episode", sort=False):
            peak = ep.loc[ep["abs_z"].idxmax()]
            spec = cfg.signals[peak["signal"]]
            severity = Severity.MEDIUM if peak["abs_z"] >= cfg.zscore_strong else Severity.LOW
            word = "aumento" if peak["direction"] == "high" else "queda"
            events.append(
                AnomalyEvent.build(
                    subject_id=peak["subject_id"],
                    hadm_id=peak["hadm_id"],
                    stay_id=peak["stay_id"],
                    modality=self.modality,
                    kind=f"{spec.name}_baseline_shift_{peak['direction']}",
                    method=self.name,
                    signal=spec.name,
                    start=ep["time"].min(),
                    end=ep["time"].max(),
                    severity=severity,
                    score=float(peak["abs_z"]),
                    description=(
                        f"{spec.label}: {word} abrupto vs. linha de base do paciente "
                        f"({peak['value']:g} {spec.unit}, z={peak['z']:.1f})"
                    ),
                    evidence={"peak_value": float(peak["value"]), "peak_z": float(peak["z"])},
                )
            )
        return events
