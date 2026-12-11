"""Adaptador opcional Azure AI Language para sentimento e frases-chave."""

from __future__ import annotations

import os

from medmonitor.audio.errors import AudioProviderError
from medmonitor.audio.ports import TextInsights
from medmonitor.config.settings import AudioConfig


class AzureLanguage:
    name = "azure-language"

    def __init__(self, settings: AudioConfig, *, text_client=None):
        self.settings = settings
        self._error_types: tuple[type[BaseException], ...] = ()
        if text_client is None:
            try:
                from azure.ai.textanalytics import TextAnalyticsClient
                from azure.core.credentials import AzureKeyCredential
                from azure.core.exceptions import AzureError
            except ImportError as exc:
                raise AudioProviderError(
                    "Azure Language requer a dependência opcional: pip install '.[azure]'."
                ) from exc
            endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT", "")
            key = os.getenv("AZURE_LANGUAGE_KEY", "")
            if not endpoint or not key:
                raise AudioProviderError(
                    "Configure AZURE_LANGUAGE_ENDPOINT e AZURE_LANGUAGE_KEY para usar Azure Language."
                )
            text_client = TextAnalyticsClient(endpoint, AzureKeyCredential(key))
            self._error_types = (AzureError,)
        self.client = text_client

    def analyze(self, text: str, language: str = "pt") -> TextInsights:
        if not text.strip():
            raise AudioProviderError("Não é possível analisar um texto vazio.")
        try:
            sentiment = self.client.analyze_sentiment([text], language=language)[0]
            phrases = self.client.extract_key_phrases([text], language=language)[0]
        except self._error_types as exc:
            raise AudioProviderError(f"Falha no Azure AI Language: {exc}") from exc
        if sentiment.is_error:
            raise AudioProviderError(f"Azure AI Language: {sentiment.error.message}")
        if phrases.is_error:
            raise AudioProviderError(f"Azure AI Language: {phrases.error.message}")
        scores = sentiment.confidence_scores
        return TextInsights(
            language=language,
            sentiment=str(sentiment.sentiment).upper(),
            sentiment_scores={
                "Positive": float(scores.positive),
                "Neutral": float(scores.neutral),
                "Negative": float(scores.negative),
            },
            key_phrases=tuple(phrases.key_phrases),
            provider=self.name,
        )
