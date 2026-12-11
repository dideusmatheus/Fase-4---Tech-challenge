import numpy as np
import pandas as pd

from medmonitor.core.stats import assign_episodes, rolling_robust_zscore


def test_rolling_zscore_flags_spike_and_ignores_stable_signal():
    values = pd.Series([80.0] * 20 + [140.0] + [80.0] * 5)
    z = rolling_robust_zscore(values, window=24, min_periods=8, min_scale=4.0)
    assert z.iloc[20] > 10
    assert z.iloc[:8].isna().all()  # sem histórico suficiente, não pontua
    assert np.nanmax(np.abs(z.drop(index=20))) < 5


def test_assign_episodes_splits_on_gap_and_group():
    t0 = pd.Timestamp("2024-01-01 00:00")
    df = pd.DataFrame(
        {
            "stay_id": [1, 1, 1, 2],
            "time": [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=9), t0],
        }
    )
    out = assign_episodes(df, ["stay_id"], "time", pd.Timedelta(hours=2))
    assert out["episode"].nunique() == 3  # {1: 2 pontos}, {1: 1 ponto isolado}, {2}
