"""Detector de padrões de movimentação do paciente durante a internação.

Consome o esquema definido em `preprocessing/movement.py`. Hoje a fonte são os
registros de enfermagem (proxy); na etapa 1, a análise de vídeo alimenta o mesmo esquema.
"""

from __future__ import annotations

import pandas as pd

from medmonitor.config.settings import MovementConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity

HOUR = pd.Timedelta(hours=1)


class MovementDetector(AnomalyDetector):
    """Três padrões clínicos relevantes:

    1. `prolonged_immobility`: intervalo longo sem reposicionamento (risco de lesão por pressão).
    2. `mobility_regression`: queda de >= N níveis na escala de mobilidade JH-HLM (declínio funcional).
    3. `movement_burst`: muita movimentação em curto período (possível agitação/inquietação).
    """

    name = "movement_patterns"
    title = "Padrões de movimentação"
    show_breakdown = True
    modality = Modality.MOVEMENT

    def __init__(self, config: MovementConfig) -> None:
        self.config = config

    def detect(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        return (
            self._prolonged_immobility(data)
            + self._mobility_regression(data)
            + self._movement_bursts(data)
        )

    def _prolonged_immobility(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        rep = data.loc[data["kind"] == "reposition"].sort_values(["stay_id", "time"]).copy()
        counts = rep.groupby("stay_id")["time"].transform("size")
        rep = rep.loc[counts >= cfg.min_reposition_records]  # só estadias bem documentadas
        rep["prev_time"] = rep.groupby("stay_id")["time"].shift()
        rep["gap_h"] = (rep["time"] - rep["prev_time"]) / HOUR
        flagged = rep.loc[rep["gap_h"] > cfg.reposition_max_gap_hours]

        return [
            AnomalyEvent.build(
                subject_id=row.subject_id,
                hadm_id=row.hadm_id,
                stay_id=row.stay_id,
                modality=self.modality,
                kind="prolonged_immobility",
                method="reposition_gap",
                signal="movement",
                start=row.prev_time,
                end=row.time,
                severity=Severity.HIGH if row.gap_h >= cfg.severe_gap_hours else Severity.MEDIUM,
                score=float(row.gap_h),
                description=(
                    f"{row.gap_h:.1f} h sem reposicionamento registrado "
                    f"(limite {cfg.reposition_max_gap_hours:g} h): risco de lesão por pressão"
                ),
                evidence={"gap_hours": float(row.gap_h)},
            )
            for row in flagged.itertuples(index=False)
        ]

    def _mobility_regression(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        mob = data.loc[data["kind"] == "mobility"].sort_values(["stay_id", "time"]).copy()
        grouped = mob.groupby("stay_id")
        mob["prev_level"] = grouped["level"].shift()
        mob["prev_time"] = grouped["time"].shift()
        mob["drop"] = mob["prev_level"] - mob["level"]
        recent = (mob["time"] - mob["prev_time"]) / HOUR <= cfg.mobility_compare_hours
        flagged = mob.loc[(mob["drop"] >= cfg.mobility_drop_levels) & recent]

        return [
            AnomalyEvent.build(
                subject_id=row.subject_id,
                hadm_id=row.hadm_id,
                stay_id=row.stay_id,
                modality=self.modality,
                kind="mobility_regression",
                method="jh_hlm_drop",
                signal="mobility",
                start=row.prev_time,
                end=row.time,
                severity=(
                    Severity.MEDIUM if row.drop >= cfg.mobility_alert_drop else Severity.LOW
                ),
                score=float(row.drop),
                description=(
                    f"Queda de mobilidade: nível JH-HLM {row.prev_level:g} -> {row.level:g} "
                    f"(-{row.drop:g} níveis)"
                ),
                evidence={"previous_level": float(row.prev_level), "level": float(row.level)},
            )
            for row in flagged.itertuples(index=False)
        ]

    def _movement_bursts(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        window = pd.Timedelta(hours=cfg.burst_window_hours)
        bucket = f"{cfg.burst_bucket_minutes}min"
        events = []
        for stay_id, group in data.groupby("stay_id", sort=False):
            # um "evento" por balde de tempo: itens charteados juntos contam uma vez
            buckets = group["time"].dt.floor(bucket).drop_duplicates().sort_values()
            counts = pd.Series(1, index=buckets.to_numpy()).rolling(window).sum()
            hits = counts[counts >= cfg.burst_min_buckets]
            if hits.empty:
                continue
            # junta janelas sobrepostas em um único evento
            start = None
            last = None
            for ts in hits.index:
                if start is None:
                    start = last = ts
                elif ts - last <= window:
                    last = ts
                else:
                    events.append(self._burst_event(group, stay_id, start, last, window))
                    start = last = ts
            events.append(self._burst_event(group, stay_id, start, last, window))
        return events

    def _burst_event(
        self, group: pd.DataFrame, stay_id: int, start: pd.Timestamp, end: pd.Timestamp,
        window: pd.Timedelta,
    ) -> AnomalyEvent:
        first = group.iloc[0]
        return AnomalyEvent.build(
            subject_id=first["subject_id"],
            hadm_id=first["hadm_id"],
            stay_id=stay_id,
            modality=self.modality,
            kind="movement_burst",
            method="activity_density",
            signal="movement",
            start=start - window,
            end=end,
            severity=Severity.LOW,
            score=float(self.config.burst_min_buckets),
            description=(
                f"Movimentação intensa: >= {self.config.burst_min_buckets} registros de "
                f"posição/atividade em {self.config.burst_window_hours:g} h (possível agitação)"
            ),
            evidence={"min_buckets": self.config.burst_min_buckets},
        )
