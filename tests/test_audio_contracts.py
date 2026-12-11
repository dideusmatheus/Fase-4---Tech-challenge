from dataclasses import FrozenInstanceError, replace

import pytest

from medmonitor.audio.ports import TextInsights, Transcript, TranscriptSegment
from medmonitor.audio.registry import build_speech_to_text, build_text_analytics
from medmonitor.config.settings import AudioConfig, PathsConfig, Settings
from medmonitor.core.models import AudioEventKind, Modality


def test_audio_dtos_are_frozen_and_defaults_are_independent():
    first = TextInsights(language="pt", sentiment="NEUTRAL")
    second = TextInsights(language="pt", sentiment="NEUTRAL")
    first.sentiment_scores["Positive"] = 0.7
    assert second.sentiment_scores == {}

    transcript = Transcript(
        text="Estou bem",
        language="pt-BR",
        duration_s=2.0,
        segments=(TranscriptSegment(0.0, 1.0, "Estou"),),
    )
    assert transcript.segments[0].text == "Estou"
    with pytest.raises(FrozenInstanceError):
        transcript.text = "alterado"


def test_audio_configuration_and_domain_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_PROVIDER_SPEECH", "whisper")
    monkeypatch.setenv("AUDIO_MIN_CLOUD_SECONDS", "12.5")
    monkeypatch.setenv("AUDIO_USE_NLP", "off")

    config = AudioConfig.from_env()
    paths = replace(PathsConfig(), data_dir=tmp_path)

    assert config.speech_provider == "whisper"
    assert config.min_cloud_seconds == 12.5
    assert config.use_nlp is False
    assert paths.audio_dir == tmp_path / "audio"
    assert Settings().audio.language == "pt-BR"
    assert Modality.AUDIO.value == "audio"
    assert AudioEventKind.RESPIRATORY_DISCOMFORT.value == "respiratory_discomfort"


def test_audio_configuration_rejects_malformed_boolean(monkeypatch):
    monkeypatch.setenv("AUDIO_CLOUD_ENABLED", "sometimes")
    with pytest.raises(ValueError, match="AUDIO_CLOUD_ENABLED"):
        AudioConfig.from_env()


@pytest.mark.parametrize(
    ("builder", "name"),
    [
        (build_speech_to_text, "not-a-provider"),
        (build_text_analytics, "not-a-provider"),
    ],
)
def test_registry_invalid_provider_lists_supported_options(builder, name):
    with pytest.raises(ValueError, match="Opções:"):
        builder(name, AudioConfig())
