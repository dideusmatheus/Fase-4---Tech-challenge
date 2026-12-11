"""Utilitários estatísticos reutilizáveis pelos detectores."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826  # converte MAD em desvio-padrão sob normalidade


def rolling_robust_zscore(
    values: pd.Series, window: int, min_periods: int, min_scale: float
) -> pd.Series:
    """Z-score robusto de cada ponto contra a janela *anterior* (mediana/MAD).

    Usa só o passado, então funciona igual em tempo real. `min_scale` evita
    divisão por ~0 quando o sinal é muito estável.
    """
    prior = values.shift(1)
    roll = prior.rolling(window, min_periods=min_periods)
    median = roll.median()
    # nanmedian: a janela inicial contém o NaN deixado pelo shift(1)
    mad = roll.apply(lambda w: np.nanmedian(np.abs(w - np.nanmedian(w))), raw=True)
    scale = np.maximum(MAD_TO_SIGMA * mad, min_scale)
    return (values - median) / scale


def robust_zscore(values: pd.Series, min_scale: float) -> pd.Series:
    """Z-score robusto contra a distribuição completa (mediana/MAD)."""
    median = values.median()
    mad = (values - median).abs().median()
    return (values - median) / max(MAD_TO_SIGMA * mad, min_scale)


def assign_episodes(
    df: pd.DataFrame, group_cols: list[str], time_col: str, max_gap: pd.Timedelta
) -> pd.DataFrame:
    """Agrupa pontos anômalos consecutivos em episódios (evita tempestade de alertas).

    Um novo episódio começa quando o grupo muda ou o intervalo ao ponto anterior
    excede `max_gap`. Devolve o DataFrame ordenado com a coluna `episode`.
    """
    out = df.sort_values([*group_cols, time_col]).copy()
    previous = out.groupby(group_cols, sort=False)[time_col].shift()
    new_episode = previous.isna() | ((out[time_col] - previous) > max_gap)
    out["episode"] = new_episode.cumsum()
    return out
