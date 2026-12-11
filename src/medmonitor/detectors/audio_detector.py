"""Detector de áudio com análise acústica local e provedores injetados."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from medmonitor.audio.events import to_events
from medmonitor.audio.ports import AcousticAnalyzer, SpeechToText, TextAnalytics, Transcript
from medmonitor.audio.results import AudioAnalysisResult
from medmonitor.audio.terms import CriticalTerm, find_critical_terms
from medmonitor.audio.vocal_rules import evaluate_vocal_features
from medmonitor.config.settings import AudioConfig
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality

_LOCAL_PROVIDERS = {"local", "local_lexicon", "local_whisper", "whisper-local"}


class AudioDetector(AnomalyDetector):
    name = "audio_detector"
    title = "Áudio (acústica, termos e sentimento)"
    modality = Modality.AUDIO
    show_breakdown = True

    def __init__(
        self,
        stt: SpeechToText | None,
        nlp: TextAnalytics | None,
        acoustic: AcousticAnalyzer,
        settings: AudioConfig,
    ):
        self.stt = stt
        self.nlp = nlp
        self.acoustic = acoustic
        self.settings = settings
        self.last_analysis: AudioAnalysisResult | None = None

    def detect(self, data: Any) -> list[AnomalyEvent]:
        return list(self.analyze(str(data)).events)

    def analyze(self, audio_path: str | Path) -> AudioAnalysisResult:
        path = str(audio_path)
        features = self.acoustic.analyze(path)
        duration_s = float(features.get("duration_s", 0.0))
        cloud_eligible = self.settings.cloud_enabled and duration_s >= self.settings.min_cloud_seconds
        transcript: Transcript | None = None
        insights = None
        speech_provider = "não utilizado"
        nlp_provider = "não utilizado"
        audio_sent_to_cloud = False
        text_sent_to_cloud = False

        if self.stt is not None:
            stt_is_local = _is_local_provider(self.stt.name)
            if stt_is_local or cloud_eligible:
                transcript = self.stt.transcribe(path, self.settings.language)
                speech_provider = self.stt.name
                audio_sent_to_cloud = not stt_is_local

        text = transcript.text if transcript else ""
        terms = find_critical_terms(text) if text else []
        if self.nlp is not None and self.settings.use_nlp and text:
            nlp_is_local = _is_local_provider(self.nlp.name)
            if nlp_is_local or cloud_eligible:
                insights = self.nlp.analyze(text, _language_code(self.settings.language))
                nlp_provider = self.nlp.name
                text_sent_to_cloud = not nlp_is_local

        candidates = evaluate_vocal_features(features, self.settings)
        events = to_events(candidates, terms, insights, self.settings, duration_s)
        providers = []
        if audio_sent_to_cloud:
            providers.append(f"áudio enviado para {speech_provider}")
        if text_sent_to_cloud:
            providers.append(f"transcrição enviada para {nlp_provider}")
        privacy_message = "; ".join(providers) if providers else "processamento 100% local"
        result = AudioAnalysisResult(
            audio_path=path,
            features=features,
            transcript=transcript,
            critical_terms=tuple(terms),
            insights=insights,
            events=tuple(events),
            speech_provider=speech_provider,
            nlp_provider=nlp_provider,
            audio_sent_to_cloud=audio_sent_to_cloud,
            text_sent_to_cloud=text_sent_to_cloud,
            privacy_message=privacy_message,
        )
        self.last_analysis = result
        return result


def _is_local_provider(name: str) -> bool:
    normalized = name.strip().lower().replace("-", "_")
    return normalized in {provider.replace("-", "_") for provider in _LOCAL_PROVIDERS} or normalized.startswith(
        "local_"
    )


def _language_code(language: str) -> str:
    return language.split("-", 1)[0].lower()
