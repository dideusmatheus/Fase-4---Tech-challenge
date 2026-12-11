import pandas as pd

from medmonitor.config.settings import MovementConfig
from medmonitor.core.models import Severity
from medmonitor.detectors.movement_detector import MovementDetector


def _movement(times, kind="reposition", levels=None):
    return pd.DataFrame(
        {"subject_id": 1, "hadm_id": 10, "stay_id": 100, "time": pd.to_datetime(times),
         "kind": kind, "level": levels if levels is not None else float("nan")}
    )


def test_long_gap_without_repositioning_is_flagged():
    times = [f"2024-01-01 {h:02d}:00" for h in range(0, 12, 2)] + ["2024-01-02 02:00"]
    events = MovementDetector(MovementConfig()).detect(_movement(times))
    gaps = [e for e in events if e.kind == "prolonged_immobility"]
    assert len(gaps) == 1
    assert gaps[0].severity == Severity.HIGH  # 16 h entre 10:00 e 02:00 do dia seguinte


def test_regular_repositioning_is_not_flagged():
    times = [f"2024-01-01 {h:02d}:00" for h in range(0, 24, 2)]
    events = MovementDetector(MovementConfig()).detect(_movement(times))
    assert [e for e in events if e.kind == "prolonged_immobility"] == []


def test_mobility_drop_of_three_levels_is_a_medium_alert():
    df = _movement(["2024-01-01 08:00", "2024-01-01 20:00"], kind="mobility", levels=[6.0, 3.0])
    events = MovementDetector(MovementConfig()).detect(df)
    drops = [e for e in events if e.kind == "mobility_regression"]
    assert [e.severity for e in drops] == [Severity.MEDIUM]
