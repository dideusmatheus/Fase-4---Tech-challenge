"""Movimentação: `[subject_id, hadm_id, stay_id, time, kind, level]`.

Este é o esquema de entrada do detector de movimentação. Na etapa 1, a análise de
vídeo (pose) deve produzir o mesmo esquema para reaproveitar o detector.

  kind = "reposition" -> mudança de decúbito/posição (level = NaN)
  kind = "mobility"   -> nível de mobilidade na escala JH-HLM, 1 (acamado) a 8 (caminha)
"""

from __future__ import annotations

import pandas as pd

MOVEMENT_COLUMNS = ["subject_id", "hadm_id", "stay_id", "time", "kind", "level"]

TURN_ITEM = 224082
POSITION_ITEM = 224093
POSITION_CHANGE_ITEM = 227952  # só vale quando value == "Done"
MOBILITY_ITEMS = (229321, 229319)  # Activity / Mobility (JH-HLM)

MOVEMENT_ITEMIDS = [TURN_ITEM, POSITION_ITEM, POSITION_CHANGE_ITEM, *MOBILITY_ITEMS]


def build_movement_frame(chartevents: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = chartevents.loc[chartevents["itemid"].isin(MOVEMENT_ITEMIDS)]

    done_only = (frame["itemid"] != POSITION_CHANGE_ITEM) | (frame["value"] == "Done")
    frame = frame.loc[done_only]

    is_mobility = frame["itemid"].isin(MOBILITY_ITEMS)
    frame = frame.loc[~is_mobility | frame["valuenum"].notna()]
    is_mobility = frame["itemid"].isin(MOBILITY_ITEMS)

    out = pd.DataFrame(
        {
            "subject_id": frame["subject_id"],
            "hadm_id": frame["hadm_id"],
            "stay_id": frame["stay_id"],
            "time": frame["charttime"],
            "kind": is_mobility.map({True: "mobility", False: "reposition"}),
            "level": frame["valuenum"].where(is_mobility),
        }
    )
    out = (
        out.drop_duplicates(["stay_id", "time", "kind"])
        .sort_values(["stay_id", "time"])
        .reset_index(drop=True)
    )
    stats = {
        "records": len(out),
        "reposition": int((out["kind"] == "reposition").sum()),
        "mobility": int((out["kind"] == "mobility").sum()),
        "stays": int(out["stay_id"].nunique()),
    }
    return out[MOVEMENT_COLUMNS], stats
