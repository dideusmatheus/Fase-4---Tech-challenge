import pandas as pd

from medmonitor.alerts.engine import AlertEngine
from medmonitor.config.settings import AlertConfig
from medmonitor.core.interfaces import AlertChannel
from medmonitor.core.models import AnomalyEvent, Modality, Severity


def _event(severity, signal="hr", start="2024-01-01 10:00", end="2024-01-01 11:00", modality=Modality.VITALS):
    return AnomalyEvent.build(
        subject_id=1, hadm_id=10, stay_id=100, modality=modality, kind=f"{signal}_x", method="t",
        signal=signal, start=pd.Timestamp(start), end=pd.Timestamp(end), severity=severity,
        score=1.0, description="desc",
    )


class _Recorder(AlertChannel):
    def __init__(self):
        self.sent, self.closed = [], False

    def send(self, alert):
        self.sent.append(alert)

    def close(self):
        self.closed = True


def test_low_severity_becomes_observation_not_alert():
    result = AlertEngine(AlertConfig(), []).build_alerts([_event(Severity.LOW)])
    assert result.alerts == [] and result.below_threshold == 1


def test_overlapping_events_on_same_signal_keep_only_the_most_severe():
    events = [_event(Severity.MEDIUM), _event(Severity.CRITICAL, start="2024-01-01 10:30")]
    result = AlertEngine(AlertConfig(), []).build_alerts(events)
    assert [a.event.severity for a in result.alerts] == [Severity.CRITICAL]
    assert result.suppressed == 1


def test_different_signals_are_not_merged():
    events = [_event(Severity.HIGH, signal="hr"), _event(Severity.HIGH, signal="spo2")]
    assert len(AlertEngine(AlertConfig(), []).build_alerts(events).alerts) == 2


def test_recipients_follow_severity_and_modality():
    event = _event(Severity.CRITICAL, signal="drug:x", modality=Modality.PRESCRIPTION)
    alert = AlertEngine(AlertConfig(), []).build_alerts([event]).alerts[0]
    assert "Médico plantonista" in alert.recipients and "Farmácia clínica" in alert.recipients


def test_dispatch_sends_to_every_channel_in_order_and_closes_them():
    a, b = _Recorder(), _Recorder()
    engine = AlertEngine(AlertConfig(), [a, b])
    alerts = engine.build_alerts(
        [_event(Severity.HIGH, start="2024-01-02 10:00", end="2024-01-02 11:00"), _event(Severity.HIGH)]
    ).alerts
    engine.dispatch(alerts)
    assert [x.alert_id for x in a.sent] == ["ALR-00001", "ALR-00002"]
    assert a.sent[0].event.start < a.sent[1].event.start  # cronológico
    assert len(b.sent) == 2 and a.closed and b.closed
