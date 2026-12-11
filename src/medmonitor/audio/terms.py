"""Léxico local de termos críticos com posições preservadas no texto original."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from medmonitor.core.models import Severity

_TERMS: tuple[tuple[str, Severity], ...] = (
    ("nao consigo respirar", Severity.CRITICAL),
    ("nao consigo respirar direito", Severity.CRITICAL),
    ("dificuldade para respirar", Severity.CRITICAL),
    ("falta de ar", Severity.CRITICAL),
    ("dor no peito", Severity.CRITICAL),
    ("sangramento intenso", Severity.CRITICAL),
    ("convulsao", Severity.CRITICAL),
    ("desmaio", Severity.HIGH),
    ("sangramento", Severity.HIGH),
    ("febre muito alta", Severity.HIGH),
    ("febre alta", Severity.HIGH),
    ("piorando", Severity.HIGH),
    ("piora", Severity.HIGH),
    ("tontura", Severity.MEDIUM),
    ("febre", Severity.MEDIUM),
    ("dor", Severity.MEDIUM),
)


@dataclass(frozen=True)
class CriticalTerm:
    phrase: str
    matched_text: str
    start: int
    end: int
    severity: Severity


def _normalize_with_positions(text: str) -> tuple[str, list[int]]:
    normalized: list[str] = []
    positions: list[int] = []
    for index, character in enumerate(text):
        folded = unicodedata.normalize("NFKD", character).casefold()
        for item in folded:
            if not unicodedata.combining(item):
                normalized.append(item)
                positions.append(index)
    return "".join(normalized), positions


def find_critical_terms(text: str) -> list[CriticalTerm]:
    normalized, positions = _normalize_with_positions(text)
    matches: list[CriticalTerm] = []
    occupied: list[tuple[int, int]] = []
    for phrase, severity in sorted(_TERMS, key=lambda item: (-len(item[0]), -item[1])):
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        for match in pattern.finditer(normalized):
            start_index, end_index = match.span()
            if any(start_index < end and start < end_index for start, end in occupied):
                continue
            start, end = positions[start_index], positions[end_index - 1] + 1
            matches.append(CriticalTerm(phrase, text[start:end], start, end, severity))
            occupied.append((start_index, end_index))
    return sorted(matches, key=lambda term: (term.start, -term.severity))
