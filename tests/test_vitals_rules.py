import pandas as pd

from medmonitor.config.settings import VitalsConfig
from medmonitor.core.models import Severity
from medmonitor.detectors.vitals_rules import ClinicalRangeDetector


def _spo2(values, start="2024-01-01 00:00"):
    times = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame(
        {"subject_id": 1, "hadm_id": 10, "stay_id": 100, "time": times,
         "signal": "spo2", "value": values}
    )


def test_single_warning_reading_is_only_low_severity():
    events = ClinicalRangeDetector(VitalsConfig()).detect(_spo2([97, 90, 97]))
    assert [e.severity for e in events] == [Severity.LOW]


def test_persistent_critical_desaturation_is_critical():
    events = ClinicalRangeDetector(VitalsConfig()).detect(_spo2([97, 85, 84, 97]))
    assert len(events) == 1  # leituras consecutivas viram um único episódio
    assert events[0].severity == Severity.CRITICAL
    assert events[0].kind == "spo2_low"
    assert events[0].evidence["extreme_value"] == 84


def test_one_critical_reading_among_warnings_is_high_not_critical():
    # 1 leitura crítica (<88) rodeada de leituras só de alerta (88-92): o episódio tem 4 pontos
    events = ClinicalRangeDetector(VitalsConfig()).detect(_spo2([97, 91, 90, 85, 91, 97]))
    assert len(events) == 1
    assert events[0].evidence["n_points"] == 4
    assert events[0].evidence["n_critical"] == 1
    assert events[0].severity == Severity.HIGH


def test_normal_values_produce_no_events():
    assert ClinicalRangeDetector(VitalsConfig()).detect(_spo2([97, 98, 99])) == []
