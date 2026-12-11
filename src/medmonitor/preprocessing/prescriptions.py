"""Prescrições: `[subject_id, hadm_id, time, drug_key, drug, formulary, dose, unit, route]`."""

from __future__ import annotations

import pandas as pd

RX_COLUMNS = [
    "subject_id", "hadm_id", "time", "drug_key", "drug", "formulary", "dose", "unit", "route",
]


def build_prescriptions_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Limpa as ordens: remove diluentes-base, doses não numéricas e normaliza nomes."""
    stats = {"raw_records": len(raw)}

    frame = raw.loc[raw["drug_type"] != "BASE"]  # soluções-base/diluentes não são terapia
    frame = frame.dropna(subset=["starttime", "drug"])
    stats["invalid_interval"] = int((frame["stoptime"] < frame["starttime"]).sum())

    dose = pd.to_numeric(frame["dose_val_rx"], errors="coerce")
    stats["non_numeric_dose"] = int(dose.isna().sum())

    out = pd.DataFrame(
        {
            "subject_id": frame["subject_id"],
            "hadm_id": frame["hadm_id"],
            "time": frame["starttime"],
            "drug_key": frame["drug"].str.strip().str.lower(),
            "drug": frame["drug"].str.strip(),
            "formulary": frame["formulary_drug_cd"].fillna(""),
            "dose": dose,
            "unit": frame["dose_unit_rx"].fillna(""),
            "route": frame["route"].fillna(""),
        }
    )
    out = out[RX_COLUMNS].sort_values(["hadm_id", "drug_key", "time"]).reset_index(drop=True)
    stats.update(records=len(out), admissions=int(out["hadm_id"].nunique()))
    return out, stats
