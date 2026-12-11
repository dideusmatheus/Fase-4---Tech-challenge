"""Detector de anomalias na evolução de prescrições (mudanças inesperadas no tratamento)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from medmonitor.config.settings import PrescriptionConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity
from medmonitor.core.stats import robust_zscore

_ORDER_KEY = ["hadm_id", "drug_key", "formulary", "unit", "route"]


class PrescriptionDetector(AnomalyDetector):
    """Três técnicas complementares sobre as ordens de medicamentos:

    1. `dose_jump`: salto de dose vs. a ordem anterior do mesmo medicamento/via/internação.
    2. `dose_outlier`: dose atípica vs. a distribuição de todas as ordens do medicamento
       (z-score robusto em escala log).
    3. `new_drug_burst`: dia com número anormal de medicamentos iniciados na internação.

    Medicamentos de alta vigilância escalam a severidade.
    """

    name = "prescription_evolution"
    title = "Evolução de prescrições"
    show_breakdown = True
    modality = Modality.PRESCRIPTION

    def __init__(self, config: PrescriptionConfig) -> None:
        self.config = config
        self._alert_pattern = "|".join(config.high_alert_drugs)

    def detect(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        rx = data.assign(
            high_alert=data["drug_key"].str.contains(self._alert_pattern, regex=True)
        )
        dosable = rx.loc[~rx["route"].isin(self.config.infusion_routes)]
        return self._dose_jumps(dosable) + self._dose_outliers(dosable) + self._new_drug_bursts(rx)

    # ------------------------------------------------------------------ dose_jump
    def _dose_jumps(self, rx: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        d = rx.loc[rx["dose"] > 0].sort_values([*_ORDER_KEY, "time"]).copy()
        grouped = d.groupby(_ORDER_KEY, sort=False)
        d["prev_dose"] = grouped["dose"].shift()
        d["prev_time"] = grouped["time"].shift()
        d["ratio"] = d["dose"] / d["prev_dose"]
        flagged = d.loc[(d["ratio"] >= cfg.jump_ratio) | (d["ratio"] <= 1 / cfg.jump_ratio)]

        events = []
        for row in flagged.itertuples(index=False):
            magnitude = max(row.ratio, 1 / row.ratio)
            severity = self._jump_severity(magnitude, bool(row.high_alert))
            direction = "aumento" if row.ratio > 1 else "redução"
            events.append(
                AnomalyEvent.build(
                    subject_id=row.subject_id,
                    hadm_id=row.hadm_id,
                    stay_id=None,
                    modality=self.modality,
                    kind="dose_jump",
                    method="dose_ratio",
                    signal=f"drug:{row.drug_key}",
                    start=row.prev_time,
                    end=row.time,
                    severity=severity,
                    score=float(magnitude),
                    description=(
                        f"{row.drug}: {direction} de dose {magnitude:.1f}x "
                        f"({row.prev_dose:g} -> {row.dose:g} {row.unit})"
                        f"{' [alta vigilância]' if row.high_alert else ''}"
                    ),
                    evidence={
                        "previous_dose": float(row.prev_dose),
                        "dose": float(row.dose),
                        "unit": row.unit,
                        "ratio": float(row.ratio),
                        "high_alert": bool(row.high_alert),
                    },
                )
            )
        return events

    def _jump_severity(self, magnitude: float, high_alert: bool) -> Severity:
        cfg = self.config
        if magnitude >= cfg.critical_jump_ratio:
            return Severity.CRITICAL if high_alert else Severity.MEDIUM
        if high_alert and magnitude >= cfg.strong_jump_ratio:
            return Severity.HIGH
        if high_alert and magnitude >= cfg.alert_jump_ratio:
            return Severity.MEDIUM
        return Severity.LOW

    # --------------------------------------------------------------- dose_outlier
    def _dose_outliers(self, rx: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        d = rx.loc[rx["dose"] > 0].copy()
        d["log_dose"] = np.log(d["dose"])
        counts = d.groupby(["drug_key", "unit"])["log_dose"].transform("size")
        d = d.loc[counts >= cfg.outlier_min_orders].copy()
        if d.empty:
            return []
        d["z"] = d.groupby(["drug_key", "unit"])["log_dose"].transform(
            lambda s: robust_zscore(s, cfg.outlier_min_scale)
        )
        flagged = d.loc[d["z"].abs() >= cfg.outlier_z]

        events = []
        for row in flagged.itertuples(index=False):
            direction = "acima" if row.z > 0 else "abaixo"
            events.append(
                AnomalyEvent.build(
                    subject_id=row.subject_id,
                    hadm_id=row.hadm_id,
                    stay_id=None,
                    modality=self.modality,
                    kind="dose_outlier",
                    method="robust_zscore_log_dose",
                    signal=f"drug:{row.drug_key}",
                    start=row.time,
                    end=row.time,
                    severity=Severity.MEDIUM if row.high_alert else Severity.LOW,
                    score=float(abs(row.z)),
                    description=(
                        f"{row.drug}: dose {row.dose:g} {row.unit} muito {direction} do usual "
                        f"para este medicamento (z={row.z:.1f})"
                        f"{' [alta vigilância]' if row.high_alert else ''}"
                    ),
                    evidence={"dose": float(row.dose), "unit": row.unit, "z": float(row.z)},
                )
            )
        return events

    # ------------------------------------------------------------- new_drug_burst
    def _new_drug_bursts(self, rx: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        first_use = rx.groupby(["hadm_id", "drug_key"], as_index=False).agg(
            time=("time", "min"), subject_id=("subject_id", "first")
        )
        first_use["day"] = first_use["time"].dt.floor("D")
        daily = first_use.groupby(["hadm_id", "day"], as_index=False).agg(
            new_drugs=("drug_key", "size"), subject_id=("subject_id", "first")
        )
        # o primeiro dia da internação sempre concentra a prescrição inicial
        admission_start = daily.groupby("hadm_id")["day"].transform("min")
        daily = daily.loc[daily["day"] > admission_start].copy()
        if daily.empty:
            return []
        daily["z"] = robust_zscore(daily["new_drugs"].astype(float), min_scale=1.0)
        flagged = daily.loc[
            (daily["new_drugs"] >= cfg.burst_min_new_drugs) & (daily["z"] >= cfg.burst_z)
        ]

        return [
            AnomalyEvent.build(
                subject_id=row.subject_id,
                hadm_id=row.hadm_id,
                stay_id=None,
                modality=self.modality,
                kind="new_drug_burst",
                method="robust_zscore_daily_count",
                signal="prescription_changes",
                start=row.day,
                end=row.day + pd.Timedelta(days=1),
                severity=Severity.MEDIUM,
                score=float(row.z),
                description=(
                    f"{row.new_drugs} medicamentos novos iniciados em um único dia "
                    f"(z={row.z:.1f}): possível mudança brusca de conduta"
                ),
                evidence={"new_drugs": int(row.new_drugs), "z": float(row.z)},
            )
            for row in flagged.itertuples(index=False)
        ]
