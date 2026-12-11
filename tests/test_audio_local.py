import wave

import numpy as np

from medmonitor.audio.acoustic import LocalAcousticAnalyzer
from medmonitor.audio.providers.local_lexicon import LocalLexicon
from medmonitor.audio.terms import find_critical_terms
from medmonitor.audio.vocal_rules import evaluate_vocal_features
from medmonitor.config.settings import AudioConfig
from medmonitor.core.models import AudioEventKind, Severity


def _write_wav(path, samples, sample_rate=16_000):
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def test_critical_terms_match_case_and_accents_with_original_positions():
    text = "Paciente: FALTA de AR e febre ALTA."
    terms = find_critical_terms(text)
    assert [term.phrase for term in terms] == ["falta de ar", "febre alta"]
    assert text[terms[0].start : terms[0].end] == "FALTA de AR"
    assert terms[0].severity == Severity.CRITICAL


def test_local_lexicon_detects_terms_and_sentiment():
    result = LocalLexicon(AudioConfig()).analyze("Estou com muita dor, medo e cansaço", "pt")
    assert result.sentiment == "NEGATIVE"
    assert result.key_phrases == ("dor",)
    assert result.provider == "local_lexicon"


def test_vocal_rules_cover_fatigue_respiratory_and_normal_features():
    config = AudioConfig()
    fatigue = evaluate_vocal_features(
        {
            "quality_low": False,
            "mean_rms": 0.01,
            "f0_mean_hz": 150,
            "f0_std_hz": 40,
            "pause_ratio": 0.4,
            "mean_pause_s": 1.0,
            "speech_rate_proxy_per_min": 40,
            "pause_rate_per_min": 10,
            "shimmer_percent": 5,
        },
        config,
    )
    respiratory = evaluate_vocal_features(
        {
            "quality_low": False,
            "mean_rms": 0.1,
            "f0_mean_hz": 150,
            "f0_std_hz": 10,
            "pause_ratio": 0.4,
            "mean_pause_s": 0.3,
            "speech_rate_proxy_per_min": 180,
            "pause_rate_per_min": 20,
            "shimmer_percent": 16,
        },
        config,
    )
    normal = evaluate_vocal_features(
        {
            "quality_low": False,
            "mean_rms": 0.1,
            "f0_mean_hz": 150,
            "f0_std_hz": 10,
            "pause_ratio": 0.1,
            "mean_pause_s": 0.2,
            "speech_rate_proxy_per_min": 180,
            "pause_rate_per_min": 5,
            "shimmer_percent": 5,
        },
        config,
    )
    assert [item.kind for item in fatigue] == [AudioEventKind.VOCAL_FATIGUE]
    assert [item.kind for item in respiratory] == [AudioEventKind.RESPIRATORY_DISCOMFORT]
    assert normal == []
    assert fatigue[0].severity == Severity.MEDIUM
    assert respiratory[0].severity == Severity.HIGH


def test_acoustic_analyzer_returns_features_and_low_quality_for_short_audio(tmp_path):
    path = tmp_path / "short.wav"
    _write_wav(path, np.sin(2 * np.pi * 180 * np.arange(4000) / 16_000) * 0.2)
    features = LocalAcousticAnalyzer(AudioConfig()).analyze(str(path))
    assert features["sample_rate_hz"] == 16_000
    assert features["duration_s"] == 0.25
    assert features["quality_low"] is True
    assert features["f0_mean_hz"] > 0
