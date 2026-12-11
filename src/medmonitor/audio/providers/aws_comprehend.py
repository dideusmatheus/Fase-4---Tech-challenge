"""Adaptador AWS Comprehend com fragmentação UTF-8 abaixo do limite de payload."""

from __future__ import annotations

import logging

from medmonitor.audio.errors import AudioProviderError
from medmonitor.audio.ports import TextInsights
from medmonitor.config.settings import AudioConfig

LOGGER = logging.getLogger(__name__)
_MAX_TEXT_BYTES = 5_000
_LANGUAGES = {"pt": "pt", "en": "en", "es": "es"}


def split_utf8(text: str, max_bytes: int = _MAX_TEXT_BYTES) -> list[str]:
    if max_bytes <= 0:
        raise ValueError("max_bytes deve ser positivo.")
    chunks: list[str] = []
    current: list[str] = []
    current_bytes = 0
    for word in text.split():
        word_parts: list[str] = []
        part: list[str] = []
        part_bytes = 0
        for character in word:
            size = len(character.encode("utf-8"))
            if part_bytes + size > max_bytes:
                word_parts.append("".join(part))
                part, part_bytes = [], 0
            part.append(character)
            part_bytes += size
        if part:
            word_parts.append("".join(part))

        for piece in word_parts:
            piece_bytes = len(piece.encode("utf-8"))
            extra = piece_bytes + (1 if current else 0)
            if current_bytes + extra > max_bytes:
                chunks.append(" ".join(current))
                current, current_bytes = [], 0
            current.append(piece)
            current_bytes += piece_bytes + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


class AwsComprehend:
    name = "aws-comprehend"

    def __init__(self, settings: AudioConfig, *, client=None, medical_client=None):
        self.settings = settings
        self._error_types: tuple[type[BaseException], ...] = ()
        if client is None or (settings.use_medical and medical_client is None):
            try:
                import boto3
                from botocore.exceptions import BotoCoreError, ClientError
            except ImportError as exc:
                raise AudioProviderError(
                    "AWS Comprehend requer a dependência opcional: pip install '.[aws]'."
                ) from exc
            self._error_types = (BotoCoreError, ClientError)
            client = client or boto3.client("comprehend", region_name=settings.region)
            if settings.use_medical:
                medical_client = medical_client or boto3.client(
                    "comprehendmedical", region_name=settings.region
                )
        self.client = client
        self.medical_client = medical_client

    def analyze(self, text: str, language: str = "pt") -> TextInsights:
        language_code = _LANGUAGES.get(language.split("-", 1)[0].lower())
        if language_code is None:
            raise AudioProviderError(f"Comprehend não suporta o idioma {language!r}.")
        chunks = split_utf8(text)
        if not chunks:
            raise AudioProviderError("Não é possível analisar um texto vazio.")

        weighted_scores: dict[str, float] = {}
        total_weight = 0
        phrases: list[str] = []
        entities: list[dict] = []
        try:
            for chunk in chunks:
                weight = len(chunk.encode("utf-8"))
                sentiment = self.client.detect_sentiment(
                    Text=chunk, LanguageCode=language_code
                )
                scores = sentiment.get("SentimentScore", {})
                for key, value in scores.items():
                    weighted_scores[key] = weighted_scores.get(key, 0.0) + float(value) * weight
                total_weight += weight
                response = self.client.detect_key_phrases(
                    Text=chunk, LanguageCode=language_code
                )
                phrases.extend(
                    item["Text"] for item in response.get("KeyPhrases", []) if item.get("Text")
                )
                if self.settings.use_medical and language_code == "en" and self.medical_client:
                    medical = self.medical_client.detect_entities_v2(Text=chunk)
                    entities.extend(medical.get("Entities", []))
            if self.settings.use_medical and language_code != "en":
                LOGGER.info("Comprehend Medical ignorado: entidades médicas exigem idioma inglês.")
        except self._error_types as exc:
            raise AudioProviderError(f"Falha no AWS Comprehend: {exc}") from exc

        scores = {
            key: value / total_weight for key, value in weighted_scores.items()
        }
        sentiment_label = max(scores, key=scores.get) if scores else "NEUTRAL"
        return TextInsights(
            language=language_code,
            sentiment=sentiment_label,
            sentiment_scores=scores,
            key_phrases=tuple(dict.fromkeys(phrases)),
            entities=tuple(entities),
            provider=self.name,
        )
