"""Adaptador local Whisper por faster-whisper, carregado somente quando selecionado."""

from __future__ import annotations

from medmonitor.audio.errors import AudioProviderError
from medmonitor.audio.ports import Transcript, TranscriptSegment
from medmonitor.config.settings import AudioConfig


class WhisperLocal:
    name = "whisper-local"

    def __init__(self, settings: AudioConfig, *, model=None):
        self.settings = settings
        if model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise AudioProviderError(
                    "Whisper local requer a dependência opcional: pip install '.[whisper]'."
                ) from exc
            try:
                model = WhisperModel(
                    settings.whisper_model, device="cpu", compute_type="int8"
                )
            except (OSError, RuntimeError) as exc:
                raise AudioProviderError(f"Não foi possível carregar o modelo Whisper: {exc}") from exc
        self.model = model

    def transcribe(self, audio_path: str, language: str = "pt-BR") -> Transcript:
        language_code = language.split("-", 1)[0].lower()
        try:
            segments, info = self.model.transcribe(
                audio_path, language=language_code, vad_filter=True
            )
            transcript_segments = tuple(
                TranscriptSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=str(segment.text).strip(),
                    confidence=max(0.0, min(1.0, 1.0 - float(segment.no_speech_prob))),
                )
                for segment in segments
                if str(segment.text).strip()
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise AudioProviderError(f"Falha no Whisper local: {exc}") from exc
        return Transcript(
            text=" ".join(segment.text for segment in transcript_segments),
            language=getattr(info, "language", None) or language_code,
            duration_s=float(getattr(info, "duration", 0.0)),
            segments=transcript_segments,
            provider=self.name,
        )
