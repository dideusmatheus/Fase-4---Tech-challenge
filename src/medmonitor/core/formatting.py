"""Pequenos helpers de formatação para as mensagens impressas no terminal."""

from __future__ import annotations

from medmonitor.core.models import Severity

SEVERITY_ICON = {
    Severity.LOW: "🔵",
    Severity.MEDIUM: "🟡",
    Severity.HIGH: "🟠",
    Severity.CRITICAL: "🔴",
}


def fmt(number: int | float) -> str:
    """Inteiro com separador de milhar brasileiro (1.234)."""
    return f"{int(number):,}".replace(",", ".")
