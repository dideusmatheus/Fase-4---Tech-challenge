"""Construção tardia de provedores para manter o núcleo independente de SDKs."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from medmonitor.config.settings import AudioConfig
from medmonitor.audio.errors import AudioProviderError
from medmonitor.audio.ports import SpeechToText, TextAnalytics

_SPEECH_PROVIDERS = {
    "aws": ("providers.aws_transcribe", "AwsTranscribe"),
    "azure": ("providers.azure_speech", "AzureSpeech"),
    "whisper": ("providers.local_whisper", "WhisperLocal"),
}
_TEXT_PROVIDERS = {
    "aws": ("providers.aws_comprehend", "AwsComprehend"),
    "azure": ("providers.azure_language", "AzureLanguage"),
    "local": ("providers.local_lexicon", "LocalLexicon"),
}


def _build(
    provider_type: str,
    name: str,
    settings: AudioConfig,
    providers: dict[str, tuple[str, str]],
) -> Any:
    try:
        module_name, class_name = providers[name.lower()]
    except KeyError as exc:
        options = ", ".join(sorted(providers))
        raise ValueError(f"Provedor {provider_type} inválido: {name!r}. Opções: {options}") from exc

    module = import_module(f".{module_name}", package="medmonitor.audio")
    provider_class = getattr(module, class_name)
    try:
        return provider_class(settings)
    except ImportError as exc:
        raise AudioProviderError(
            f"Dependência necessária para o provedor {name!r} não está instalada: {exc}"
        ) from exc


def build_speech_to_text(name: str, settings: AudioConfig) -> SpeechToText:
    return _build("speech", name, settings, _SPEECH_PROVIDERS)


def build_text_analytics(name: str, settings: AudioConfig) -> TextAnalytics:
    return _build("NLP", name, settings, _TEXT_PROVIDERS)
