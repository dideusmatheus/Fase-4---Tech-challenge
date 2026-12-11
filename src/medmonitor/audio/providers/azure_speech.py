"""Adaptador opcional Azure Speech com reconhecimento contínuo."""

from __future__ import annotations

import os
from threading import Event

from medmonitor.audio.errors import AudioProviderError
from medmonitor.audio.ports import Transcript, TranscriptSegment
from medmonitor.config.settings import AudioConfig

_TICKS_PER_SECOND = 10_000_000


class AzureSpeech:
    name = "azure-speech"

    def __init__(self, settings: AudioConfig, *, speech_sdk=None):
        self.settings = settings
        if speech_sdk is None:
            try:
                import azure.cognitiveservices.speech as speech_sdk
            except ImportError as exc:
                raise AudioProviderError(
                    "Azure Speech requer a dependência opcional: pip install '.[azure]'."
                ) from exc
        self.sdk = speech_sdk
        self.key = os.getenv("AZURE_SPEECH_KEY", "")
        self.region = os.getenv("AZURE_SPEECH_REGION", settings.region)
        if not self.key or not self.region:
            raise AudioProviderError(
                "Configure AZURE_SPEECH_KEY e AZURE_SPEECH_REGION para usar Azure Speech."
            )

    def transcribe(self, audio_path: str, language: str = "pt-BR") -> Transcript:
        config = self.sdk.SpeechConfig(subscription=self.key, region=self.region)
        config.speech_recognition_language = language
        audio = self.sdk.audio.AudioConfig(filename=audio_path)
        recognizer = self.sdk.SpeechRecognizer(speech_config=config, audio_config=audio)
        completed = Event()
        segments: list[TranscriptSegment] = []
        failures: list[str] = []

        def on_recognized(event) -> None:
            result = event.result
            if result.reason != self.sdk.ResultReason.RecognizedSpeech or not result.text:
                return
            start = float(result.offset) / _TICKS_PER_SECOND
            duration = float(result.duration) / _TICKS_PER_SECOND
            segments.append(TranscriptSegment(start, start + duration, result.text))

        def on_stopped(event) -> None:
            if getattr(event, "reason", None) == self.sdk.CancellationReason.Error:
                failures.append(getattr(event, "error_details", "Erro de reconhecimento Azure."))
            completed.set()

        recognizer.recognized.connect(on_recognized)
        recognizer.session_stopped.connect(on_stopped)
        recognizer.canceled.connect(on_stopped)
        failure: AudioProviderError | None = None
        try:
            recognizer.start_continuous_recognition_async().get()
            if not completed.wait(self.settings.timeout_s):
                failure = AudioProviderError(
                    f"Timeout aguardando Azure Speech ({self.settings.timeout_s:.0f} s)."
                )
        except RuntimeError as exc:
            failure = AudioProviderError(f"Falha no Azure Speech: {exc}")
        finally:
            try:
                recognizer.stop_continuous_recognition_async().get()
            except RuntimeError as exc:
                if failure is None:
                    failure = AudioProviderError(f"Falha ao encerrar Azure Speech: {exc}")
        if failure is not None:
            raise failure
        if failures:
            raise AudioProviderError(f"Falha no Azure Speech: {failures[0]}")

        segments.sort(key=lambda segment: segment.start)
        return Transcript(
            text=" ".join(segment.text for segment in segments),
            language=language,
            duration_s=max((segment.end for segment in segments), default=0.0),
            segments=tuple(segments),
            provider=self.name,
        )
