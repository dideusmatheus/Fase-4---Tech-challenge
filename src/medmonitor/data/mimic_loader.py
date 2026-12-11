"""Leitura das tabelas do MIMIC-IV Demo (isola o formato de arquivo do resto do sistema)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

_CHARTEVENT_COLS = ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum"]
_RX_COLS = [
    "subject_id", "hadm_id", "starttime", "stoptime", "drug_type", "drug",
    "formulary_drug_cd", "dose_val_rx", "dose_unit_rx", "route",
]


class MimicLoader:
    def __init__(self, root: Path) -> None:
        self.root = root

    def chartevents(self, itemids: Iterable[int], chunksize: int = 250_000) -> pd.DataFrame:
        """Lê `chartevents` em blocos, mantendo só os itens pedidos (baixo uso de memória)."""
        wanted = set(itemids)
        parts = []
        reader = pd.read_csv(
            self.root / "icu" / "chartevents.csv.gz",
            usecols=_CHARTEVENT_COLS,
            parse_dates=["charttime"],
            chunksize=chunksize,
        )
        for chunk in reader:
            parts.append(chunk[chunk["itemid"].isin(wanted)])
        frame = pd.concat(parts, ignore_index=True)
        return frame

    def prescriptions(self) -> pd.DataFrame:
        frame = pd.read_csv(
            self.root / "hosp" / "prescriptions.csv.gz",
            usecols=_RX_COLS,
            parse_dates=["starttime", "stoptime"],
        )
        return frame
