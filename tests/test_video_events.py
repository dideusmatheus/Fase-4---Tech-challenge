import pandas as pd

from medmonitor.alerts.engine import AlertEngine
from medmonitor.config.settings import AlertConfig, VideoConfig
from medmonitor.core.models import Modality, Severity
from medmonitor.video.deviations import Deviation
from medmonitor.video.events import to_events

CONFIG = VideoConfig()


def _deviation(kind="low_flexion", exercise="A", start=10.0, severity=Severity.HIGH, score=20.0):
    return Deviation(kind, exercise, start, start + 4, severity, score, f"{kind} em {exercise}", {"x": 1})


def test_event_maps_time_modality_and_subject():
    event = to_events([_deviation(start=30.0)], CONFIG)[0]
    assert event.modality == Modality.VIDEO
    assert event.subject_id == CONFIG.patient_id
    assert event.start == CONFIG.recording_start + pd.Timedelta(seconds=30)
    assert event.signal == "video:low_flexion:A"
    assert event.evidence["video_inicio_s"] == 30.0


def test_engine_builds_alert_for_physiotherapy_and_ignores_low_severity():
    events = to_events([_deviation(), _deviation("fatigue", severity=Severity.LOW)], CONFIG)
    result = AlertEngine(AlertConfig(), channels=[]).build_alerts(events)
    assert len(result.alerts) == 1 and result.below_threshold == 1
    assert "Fisioterapia" in result.alerts[0].recipients
    assert "Médico plantonista" in result.alerts[0].recipients


def test_engine_collapses_repeated_signal_in_same_exercise():
    events = to_events([_deviation(start=10), _deviation(start=40, severity=Severity.MEDIUM)], CONFIG)
    result = AlertEngine(AlertConfig(), channels=[]).build_alerts(events)
    assert len(result.alerts) == 1 and result.suppressed == 1
