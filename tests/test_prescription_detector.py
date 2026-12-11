import pandas as pd

from medmonitor.config.settings import PrescriptionConfig
from medmonitor.core.models import Severity
from medmonitor.detectors.prescription_detector import PrescriptionDetector


def _orders(drug, doses, route="IV"):
    times = pd.date_range("2024-01-01 08:00", periods=len(doses), freq="12h")
    return pd.DataFrame(
        {"subject_id": 1, "hadm_id": 10, "time": times, "drug_key": drug.lower(),
         "drug": drug, "formulary": "X", "dose": doses, "unit": "mg", "route": route}
    )


def test_big_jump_in_high_alert_drug_is_critical():
    events = PrescriptionDetector(PrescriptionConfig()).detect(_orders("Heparin", [5.0, 5.0, 60.0]))
    jumps = [e for e in events if e.kind == "dose_jump"]
    assert len(jumps) == 1
    assert jumps[0].severity == Severity.CRITICAL


def test_same_jump_in_common_drug_is_only_an_observation():
    events = PrescriptionDetector(PrescriptionConfig()).detect(_orders("Vitamin C", [5.0, 5.0, 30.0]))
    jumps = [e for e in events if e.kind == "dose_jump"]
    assert [e.severity for e in jumps] == [Severity.LOW]


def test_infusion_route_is_ignored_because_dose_is_bag_content():
    events = PrescriptionDetector(PrescriptionConfig()).detect(
        _orders("Hydromorphone", [0.2, 20.0], route="IVPCA")
    )
    assert [e for e in events if e.kind == "dose_jump"] == []


def test_stable_dose_has_no_jump():
    events = PrescriptionDetector(PrescriptionConfig()).detect(_orders("Heparin", [5.0, 5.0, 5.5]))
    assert [e for e in events if e.kind == "dose_jump"] == []
