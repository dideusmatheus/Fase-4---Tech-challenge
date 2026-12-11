"""Sinais vitais: tabela longa `[subject_id, hadm_id, stay_id, time, signal, value]`."""

from __future__ import annotations

import pandas as pd

from medmonitor.config.settings import SignalSpec

VITALS_COLUMNS = ["subject_id", "hadm_id", "stay_id", "time", "signal", "value"]


def vital_itemids(specs: dict[str, SignalSpec]) -> list[int]:
    return [item for spec in specs.values() for item in spec.itemids]


def build_vitals_frame(
    chartevents: pd.DataFrame, specs: dict[str, SignalSpec]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normaliza os sinais vitais, descarta artefatos e resolve itens redundantes.

    Quando há pressão arterial invasiva e não invasiva no mesmo instante, vale o
    item de maior prioridade (invasivo).
    """
    lookup = {
        item: (spec.name, priority)
        for spec in specs.values()
        for priority, item in enumerate(spec.itemids)
    }
    frame = chartevents.loc[chartevents["itemid"].isin(lookup) & chartevents["valuenum"].notna()]
    frame = frame.assign(
        signal=frame["itemid"].map(lambda i: lookup[i][0]),
        priority=frame["itemid"].map(lambda i: lookup[i][1]),
        time=frame["charttime"],
        value=frame["valuenum"].astype(float),
    )

    lows = frame["signal"].map(lambda s: specs[s].plausible[0])
    highs = frame["signal"].map(lambda s: specs[s].plausible[1])
    plausible = (frame["value"] >= lows) & (frame["value"] <= highs)
    stats = {"raw_records": len(frame), "dropped_implausible": int((~plausible).sum())}

    frame = (
        frame.loc[plausible]
        .sort_values(["stay_id", "signal", "time", "priority"])
        .drop_duplicates(["stay_id", "signal", "time"], keep="first")
    )
    frame = frame[VITALS_COLUMNS].sort_values(["stay_id", "signal", "time"]).reset_index(drop=True)
    stats.update(records=len(frame), stays=int(frame["stay_id"].nunique()))
    return frame, stats
