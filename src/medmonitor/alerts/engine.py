"""Motor de alertas: transforma eventos em alertas priorizados, sem duplicidade."""

from __future__ import annotations

import time
from dataclasses import dataclass

from medmonitor.config.settings import AlertConfig
from medmonitor.core.interfaces import AlertChannel
from medmonitor.core.models import Alert, AnomalyEvent


@dataclass(frozen=True)
class AlertBuildResult:
    alerts: list[Alert]
    below_threshold: int  # eventos de baixa severidade (ficam como observação)
    suppressed: int  # eventos redundantes absorvidos por um alerta mais grave


class AlertEngine:
    def __init__(self, config: AlertConfig, channels: list[AlertChannel]) -> None:
        self.config = config
        self.channels = channels

    def build_alerts(self, events: list[AnomalyEvent]) -> AlertBuildResult:
        cfg = self.config
        candidates = [e for e in events if e.severity >= cfg.min_severity]
        below = len(events) - len(candidates)

        # mais grave primeiro: o alerta mais severo absorve os redundantes do mesmo sinal
        candidates.sort(key=lambda e: (-e.severity, -e.score, e.start))
        kept: dict[tuple[int, str], list[AnomalyEvent]] = {}
        suppressed = 0
        for event in candidates:
            siblings = kept.setdefault((event.subject_id, event.signal), [])
            if any(self._overlaps(event, other) for other in siblings):
                suppressed += 1
                continue
            siblings.append(event)

        selected = sorted(
            (e for group in kept.values() for e in group), key=lambda e: (e.start, -e.severity)
        )
        alerts = [self._to_alert(i, e) for i, e in enumerate(selected, start=1)]
        return AlertBuildResult(alerts, below, suppressed)

    def dispatch(self, alerts: list[Alert], replay_delay: float = 0.0) -> None:
        """Envia os alertas em ordem cronológica (replay do fluxo em 'tempo real')."""
        try:
            for alert in alerts:
                for channel in self.channels:
                    channel.send(alert)
                if replay_delay > 0:
                    time.sleep(replay_delay)
        finally:
            for channel in self.channels:
                channel.close()

    def _overlaps(self, a: AnomalyEvent, b: AnomalyEvent) -> bool:
        margin = self.config.correlation_window
        return a.start <= b.end + margin and b.start <= a.end + margin

    def _to_alert(self, number: int, event: AnomalyEvent) -> Alert:
        cfg = self.config
        recipients = list(cfg.recipients_by_severity[event.severity])
        for extra in cfg.extra_recipients_by_modality.get(event.modality, ()):
            if extra not in recipients:
                recipients.append(extra)
        where = f"paciente {event.subject_id}"
        if event.hadm_id is not None:
            where += f" (internação {event.hadm_id})"
        return Alert(
            alert_id=f"ALR-{number:05d}",
            event=event,
            recipients=tuple(recipients),
            message=(
                f"[{event.severity.label}] {event.start:%Y-%m-%d %H:%M} | {where} | "
                f"{event.description}"
            ),
        )
