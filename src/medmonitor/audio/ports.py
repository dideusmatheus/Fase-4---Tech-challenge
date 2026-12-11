"""Portas e DTOs para os componentes de áudio e análise textual."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    confidence: float | None = None


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration_s: float
    segments: tuple[TranscriptSegment, ...] = ()
    provider: str = ""


@dataclass(frozen=True)
class TextInsights:
    language: str
    sentiment: str
    sentiment_scores: dict[str, float] = field(default_factory=dict)
    key_phrases: tuple[str, ...] = ()
    entities: tuple[dict[str, Any], ...] = ()
    provider: str = ""


class SpeechToText(Protocol):
    name: str

    def transcribe(self, audio_path: str, language: str = "pt-BR") -> Transcript: ...


class TextAnalytics(Protocol):
    name: str

    def analyze(self, text: str, language: str = "pt") -> TextInsights: ...


class AcousticAnalyzer(Protocol):
    name: str

    def analyze(self, audio_path: str) -> dict[str, Any]: ...
