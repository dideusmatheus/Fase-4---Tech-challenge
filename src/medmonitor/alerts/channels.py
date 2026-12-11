"""Canais de entrega de alertas. Novos canais (e-mail, Teams, SMS) implementam AlertChannel."""

from __future__ import annotations

import json
from pathlib import Path

from medmonitor.core.formatting import SEVERITY_ICON, fmt
from medmonitor.core.interfaces import AlertChannel
from medmonitor.core.models import Alert, Severity


class ConsoleChannel(AlertChannel):
    """Imprime no terminal só os alertas mais graves (o restante vai para o arquivo)."""

    def __init__(self, min_severity: Severity, max_alerts: int) -> None:
        self.min_severity = min_severity
        self.max_alerts = max_alerts
        self._shown = 0
        self._omitted = 0

    def send(self, alert: Alert) -> None:
        event = alert.event
        if event.severity < self.min_severity:
            return
        if self._shown >= self.max_alerts:
            self._omitted += 1
            return
        self._shown += 1
        icon = SEVERITY_ICON[event.severity]
        print(
            f"   {icon} {alert.alert_id} | {event.start:%Y-%m-%d %H:%M} | "
            f"paciente {event.subject_id}"
        )
        print(f"      {event.description}")
        print(f"      📣 Notifica: {', '.join(alert.recipients)}")

    def close(self) -> None:
        if self._omitted:
            print(
                f"   ... e mais {fmt(self._omitted)} alertas de severidade "
                f"{self.min_severity.label} (todos estão em alerts.jsonl)"
            )


class JsonlChannel(AlertChannel):
    """Registra todos os alertas, um JSON por linha (auditável e reprocessável)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8")

    def send(self, alert: Alert) -> None:
        self._file.write(json.dumps(alert.to_record(), ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._file.close()
