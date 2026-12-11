from medmonitor.audio.ports import TextInsights, Transcript
from medmonitor.audio.providers.local_lexicon import LocalLexicon
from medmonitor.config.settings import AudioConfig
from medmonitor.core.models import AudioEventKind, Modality, Severity
from medmonitor.detectors.audio_detector import AudioDetector


class FakeAcoustic:
    name = "local_acoustic"

    def analyze(self, audio_path):
        return {
            "duration_s": 60.0,
            "speech_duration_s": 55.0,
            "mean_rms": 0.1,
            "f0_mean_hz": 150.0,
            "f0_std_hz": 10.0,
            "pause_ratio": 0.1,
            "mean_pause_s": 0.2,
            "speech_rate_proxy_per_min": 180.0,
            "pause_rate_per_min": 5.0,
            "shimmer_percent": 5.0,
            "voiced_ratio": 0.9,
            "quality_low": False,
        }


class FakeSpeech:
    name = "aws-transcribe"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, language="pt-BR"):
        self.calls.append((audio_path, language))
        return Transcript(
            text="Estou com falta de ar e dor.",
            language=language,
            duration_s=60.0,
            provider=self.name,
        )


class FakeNlp:
    name = "aws-comprehend"

    def __init__(self):
        self.calls = []

    def analyze(self, text, language="pt"):
        self.calls.append((text, language))
        return TextInsights(
            language=language,
            sentiment="NEGATIVE",
            sentiment_scores={"Negative": 0.91, "Positive": 0.02, "Neutral": 0.07},
            provider=self.name,
        )


def test_audio_detector_integrates_fake_providers_and_maps_events():
    settings = AudioConfig(min_cloud_seconds=30)
    speech, nlp = FakeSpeech(), FakeNlp()
    detector = AudioDetector(speech, nlp, FakeAcoustic(), settings)

    result = detector.analyze("consultation.wav")

    assert speech.calls == [("consultation.wav", "pt-BR")]
    assert nlp.calls == [("Estou com falta de ar e dor.", "pt")]
    assert result.audio_sent_to_cloud is True
    assert result.text_sent_to_cloud is True
    assert "áudio enviado para aws-transcribe" in result.privacy_message
    assert result.events[0].kind == AudioEventKind.CRITICAL_TERM.value
    assert result.events[0].severity == Severity.CRITICAL
    assert result.events[0].modality == Modality.AUDIO
    assert any(event.severity == Severity.LOW for event in result.events)
    assert detector.detect("consultation.wav")[-1].modality == Modality.AUDIO


def test_detector_blocks_cloud_for_short_audio_and_keeps_local_lexicon():
    settings = AudioConfig(min_cloud_seconds=61)
    speech, nlp = FakeSpeech(), FakeNlp()
    detector = AudioDetector(speech, nlp, FakeAcoustic(), settings)

    result = detector.analyze("short.wav")

    assert speech.calls == []
    assert nlp.calls == []
    assert result.transcript is None
    assert result.speech_provider == "não utilizado"
    assert result.nlp_provider == "não utilizado"
    assert result.audio_sent_to_cloud is False
    assert result.privacy_message == "processamento 100% local"


def test_no_cloud_allows_local_providers_and_blocks_cloud_nlp():
    settings = AudioConfig(cloud_enabled=False)
    speech = type(
        "LocalSpeech",
        (),
        {
            "name": "whisper-local",
            "transcribe": lambda self, path, language: Transcript(
                "Estou com dor", language, 60.0, provider=self.name
            ),
        },
    )()
    detector = AudioDetector(speech, FakeNlp(), FakeAcoustic(), settings)

    result = detector.analyze("local.wav")

    assert result.transcript is not None
    assert result.insights is None
    assert result.audio_sent_to_cloud is False
    assert result.text_sent_to_cloud is False
    assert result.privacy_message == "processamento 100% local"


def test_detector_can_run_local_nlp_without_speech_provider():
    settings = AudioConfig(use_nlp=True)
    local_nlp = LocalLexicon(settings)
    detector = AudioDetector(None, local_nlp, FakeAcoustic(), settings)

    result = detector.analyze("local.wav")

    assert result.speech_provider == "não utilizado"
    assert result.insights is None
    assert result.events == ()
