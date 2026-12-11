"""Contratos (ports) que permitem trocar/estender detectores e canais sem mexer no pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from medmonitor.core.models import Alert, AnomalyEvent, Modality


class AnomalyDetector(ABC):
    """Um detector recebe um DataFrame no esquema da sua modalidade e devolve eventos."""

    name: str  # identificador técnico (aparece em relatórios e CSV)
    title: str  # nome legível para o console
    modality: Modality
    show_breakdown: bool = False  # detalhar a contagem por tipo de evento no console

    @abstractmethod
    def detect(self, data: Any) -> list[AnomalyEvent]: ...


class AlertChannel(ABC):
    """Destino de um alerta (console, arquivo, e-mail, Teams, ...)."""

    @abstractmethod
    def send(self, alert: Alert) -> None: ...

    def close(self) -> None:  # noqa: B027 - hook opcional
        """Libera recursos ao final do despacho."""
