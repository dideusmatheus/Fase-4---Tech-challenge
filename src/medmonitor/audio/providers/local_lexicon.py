"""Análise local de sentimento e termos críticos sem chamadas de rede."""

from __future__ import annotations

import unicodedata

from medmonitor.audio.ports import TextInsights
from medmonitor.audio.terms import find_critical_terms
from medmonitor.config.settings import AudioConfig

_NEGATIVE = {
    "dor", "piora", "piorando", "medo", "triste", "cansado", "cansada", "cansaco",
    "dificil", "mal",
}
_POSITIVE = {"bem", "melhor", "melhorando", "feliz", "obrigado", "obrigada"}


def _normalize_word(word: str) -> str:
    normalized = unicodedata.normalize("NFKD", word.casefold())
    return "".join(character for character in normalized if not unicodedata.combining(character))


class LocalLexicon:
    name = "local_lexicon"

    def __init__(self, settings: AudioConfig):
        self.settings = settings

    def analyze(self, text: str, language: str = "pt") -> TextInsights:
        terms = find_critical_terms(text)
        normalized_words = {_normalize_word(term.strip(".,!?;:()[]{}\"'")) for term in text.split()}
        negative = sum(term in normalized_words for term in _NEGATIVE)
        positive = sum(term in normalized_words for term in _POSITIVE)
        if negative > positive:
            sentiment = "NEGATIVE"
        elif positive > negative:
            sentiment = "POSITIVE"
        else:
            sentiment = "NEUTRAL"
        total = max(1, negative + positive)
        return TextInsights(
            language=language,
            sentiment=sentiment,
            sentiment_scores={
                "Positive": positive / total,
                "Negative": negative / total,
                "Neutral": 1.0 if total == 1 and positive == negative else 0.0,
            },
            key_phrases=tuple(dict.fromkeys(term.phrase for term in terms)),
            entities=tuple(
                {
                    "text": term.matched_text,
                    "start": term.start,
                    "end": term.end,
                    "severity": term.severity.name,
                }
                for term in terms
            ),
            provider=self.name,
        )
