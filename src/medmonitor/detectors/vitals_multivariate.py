"""Detector 3 de sinais vitais: Isolation Forest sobre o vetor de sinais (multivariado)."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest

from medmonitor.config.settings import VitalsConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity
from medmonitor.core.stats import MAD_TO_SIGMA, assign_episodes


class IsolationForestDetector(AnomalyDetector):
    """Detecta combinações atípicas entre sinais que, isoladas, parecem normais.

    Aprendizado não supervisionado: cada hora vira um vetor (FC, PAS, PAD, SpO2, FR);
    a floresta isola as horas raras da população. A explicação aponta os sinais que
    mais se afastam da mediana populacional.
    """

    name = "isolation_forest"
    title = "Combinações atípicas de sinais (Isolation Forest)"
    modality = Modality.VITALS

    def __init__(self, config: VitalsConfig) -> None:
        self.config = config

    def detect(self, data: pd.DataFrame) -> list[AnomalyEvent]:
        cfg = self.config
        features = list(cfg.signals)
        hourly = self._hourly_matrix(data, features)
        if len(hourly) < cfg.iforest_min_rows:
            print(f"   ⚠️  Poucos dados para o Isolation Forest ({len(hourly)} linhas); técnica ignorada")
            return []

        model = IsolationForest(
            n_estimators=cfg.iforest_trees,
            contamination=cfg.iforest_contamination,
            random_state=cfg.random_state,
        )
        x = hourly[features]
        model.fit(x)
        flagged = hourly.loc[model.predict(x) == -1].copy()
        flagged["anomaly_score"] = -model.score_samples(x.loc[flagged.index])
        if flagged.empty:
            return []

        median = x.median()
        scale = ((x - median).abs().median() * MAD_TO_SIGMA).clip(lower=1e-6)

        flagged = assign_episodes(flagged, ["stay_id"], "time", cfg.episode_gap)
        events = []
        for _, ep in flagged.groupby("episode", sort=False):
            peak = ep.loc[ep["anomaly_score"].idxmax()]
            deviation = ((peak[features] - median) / scale).abs().sort_values(ascending=False)
            top = deviation.index[:2].tolist()
            readings = ", ".join(f"{f.upper()}={peak[f]:.0f}" for f in features)
            events.append(
                AnomalyEvent.build(
                    subject_id=peak["subject_id"],
                    hadm_id=peak["hadm_id"],
                    stay_id=peak["stay_id"],
                    modality=self.modality,
                    kind="multivariate_pattern",
                    method=self.name,
                    signal="multivariate",
                    start=ep["time"].min(),
                    end=ep["time"].max(),
                    severity=Severity.MEDIUM if len(ep) >= 2 else Severity.LOW,
                    score=float(peak["anomaly_score"]),
                    description=(
                        f"Combinação atípica de sinais vitais ({readings}); "
                        f"maior desvio em: {', '.join(s.upper() for s in top)}"
                    ),
                    evidence={
                        "peak_values": {f: float(peak[f]) for f in features},
                        "top_contributors": top,
                    },
                )
            )
        return events

    def _hourly_matrix(self, data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        hourly = (
            data.assign(time=data["time"].dt.floor("h"))
            .pivot_table(
                index=["stay_id", "time"], columns="signal", values="value", aggfunc="mean"
            )
            .reindex(columns=features)
            .reset_index()
            .sort_values(["stay_id", "time"])
        )
        # sinais medidos em cadências diferentes: propaga a última leitura por até N horas
        limit = self.config.iforest_ffill_hours
        hourly[features] = hourly.groupby("stay_id")[features].ffill(limit=limit)
        hourly = hourly.dropna(subset=features).reset_index(drop=True)

        ids = data.drop_duplicates("stay_id")[["stay_id", "subject_id", "hadm_id"]]
        return hourly.merge(ids, on="stay_id", how="left")
