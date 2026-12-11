import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from medmonitor.audio.errors import AudioProviderError, UnsupportedLanguageError
from medmonitor.audio.providers.aws_comprehend import AwsComprehend, split_utf8
from medmonitor.audio.providers.aws_transcribe import AwsTranscribe, parse_transcribe_output
from medmonitor.audio.providers.azure_language import AzureLanguage
from medmonitor.audio.providers.azure_speech import AzureSpeech
from medmonitor.audio.providers.local_whisper import WhisperLocal
from medmonitor.audio.registry import build_speech_to_text, build_text_analytics
from medmonitor.config.settings import AudioConfig


FIXTURE = Path(__file__).parent / "fixtures" / "audio_transcribe.json"


def test_transcribe_fixture_maps_words_and_duration():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    transcript = parse_transcribe_output(payload)

    assert transcript.text == "Olá estou melhor"
    assert transcript.language == "pt-BR"
    assert transcript.duration_s == 1.4
    assert [segment.text for segment in transcript.segments] == ["Olá", "estou", "melhor"]
    assert transcript.segments[0].confidence == 0.98


def test_aws_transcribe_uploads_polls_and_uses_vocabulary(tmp_path):
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))

    class FakeS3:
        uploaded = None

        def upload_file(self, path, bucket, key):
            self.uploaded = (path, bucket, key)

        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(json.dumps(payload).encode("utf-8"))}

    class FakeTranscribe:
        request = None

        def start_transcription_job(self, **kwargs):
            self.request = kwargs

        def get_transcription_job(self, **kwargs):
            return {
                "TranscriptionJob": {
                    "TranscriptionJobStatus": "COMPLETED",
                }
            }

    audio_path = tmp_path / "consultation.wav"
    audio_path.write_bytes(b"synthetic")
    s3, transcribe = FakeS3(), FakeTranscribe()
    settings = AudioConfig(bucket="test-bucket", vocabulary_name="clinical-pt")
    provider = AwsTranscribe(settings, s3_client=s3, transcribe_client=transcribe)

    result = provider.transcribe(str(audio_path))

    assert s3.uploaded[1] == "test-bucket"
    assert s3.uploaded[2].endswith(".wav")
    assert transcribe.request["LanguageCode"] == "pt-BR"
    assert transcribe.request["Settings"] == {"VocabularyName": "clinical-pt"}
    assert result.provider == "aws-transcribe"


def test_transcribe_medical_rejects_portuguese():
    provider = AwsTranscribe(
        AudioConfig(bucket="test-bucket", use_medical=True),
        s3_client=object(),
        transcribe_client=object(),
    )
    with pytest.raises(UnsupportedLanguageError, match="en-US/es-US"):
        provider.transcribe("audio.wav", "pt-BR")


def test_comprehend_splits_utf8_payload_and_skips_medical_for_portuguese():
    class FakeClient:
        text_chunks = []

        def detect_sentiment(self, Text, LanguageCode):
            self.text_chunks.append(Text)
            assert LanguageCode == "pt"
            return {
                "Sentiment": "NEGATIVE",
                "SentimentScore": {
                    "Positive": 0.1,
                    "Negative": 0.8,
                    "Neutral": 0.1,
                },
            }

        def detect_key_phrases(self, Text, LanguageCode):
            return {"KeyPhrases": [{"Text": "dor"}]}

    class FakeMedical:
        calls = 0

        def detect_entities_v2(self, Text):
            self.calls += 1
            return {"Entities": []}

    client, medical = FakeClient(), FakeMedical()
    provider = AwsComprehend(
        AudioConfig(use_medical=True), client=client, medical_client=medical
    )
    result = provider.analyze("á" * 2_600, "pt-BR")

    assert len(client.text_chunks) == 2
    assert all(len(chunk.encode("utf-8")) <= 5_000 for chunk in client.text_chunks)
    assert result.sentiment == "Negative"
    assert result.key_phrases == ("dor",)
    assert medical.calls == 0


def test_split_utf8_does_not_break_codepoints_or_drop_text():
    text = "palavra " + "é" * 30 + " fim"
    chunks = split_utf8(text, max_bytes=10)
    assert all(len(chunk.encode("utf-8")) <= 10 for chunk in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_azure_language_adapter_maps_fake_sdk_results():
    sentiment = SimpleNamespace(
        is_error=False,
        sentiment="negative",
        confidence_scores=SimpleNamespace(positive=0.1, neutral=0.2, negative=0.7),
    )
    phrases = SimpleNamespace(is_error=False, key_phrases=["falta de ar"])

    class FakeClient:
        def analyze_sentiment(self, text, language):
            assert text == ["Estou com falta de ar"]
            assert language == "pt"
            return [sentiment]

        def extract_key_phrases(self, text, language):
            return [phrases]

    result = AzureLanguage(AudioConfig(), text_client=FakeClient()).analyze(
        "Estou com falta de ar", "pt"
    )
    assert result.sentiment == "NEGATIVE"
    assert result.sentiment_scores["Negative"] == 0.7
    assert result.key_phrases == ("falta de ar",)


def test_azure_speech_adapter_collects_continuous_recognition(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "brazilsouth")

    class Signal:
        def connect(self, callback):
            self.callback = callback

    class Operation:
        def __init__(self, callback=None):
            self.callback = callback

        def get(self):
            if self.callback:
                self.callback()

    class FakeRecognizer:
        def __init__(self, **kwargs):
            self.recognized = Signal()
            self.session_stopped = Signal()
            self.canceled = Signal()

        def start_continuous_recognition_async(self):
            def finish():
                result = SimpleNamespace(
                    reason=1,
                    text="Olá",
                    offset=0,
                    duration=8_000_000,
                )
                self.recognized.callback(SimpleNamespace(result=result))
                self.session_stopped.callback(SimpleNamespace(reason=0))

            return Operation(finish)

        def stop_continuous_recognition_async(self):
            return Operation()

    sdk = SimpleNamespace(
        SpeechConfig=lambda **kwargs: SimpleNamespace(),
        audio=SimpleNamespace(AudioConfig=lambda **kwargs: object()),
        SpeechRecognizer=FakeRecognizer,
        ResultReason=SimpleNamespace(RecognizedSpeech=1),
        CancellationReason=SimpleNamespace(Error=2),
    )
    result = AzureSpeech(AudioConfig(timeout_s=1), speech_sdk=sdk).transcribe("audio.wav")

    assert result.text == "Olá"
    assert result.duration_s == 0.8
    assert result.provider == "azure-speech"


def test_whisper_adapter_maps_segments_from_local_model():
    segments = [
        SimpleNamespace(
            start=0.1, end=0.8, text=" Olá ", no_speech_prob=0.05
        )
    ]
    info = SimpleNamespace(language="pt", duration=1.2)

    class FakeModel:
        def transcribe(self, audio_path, language, vad_filter):
            assert language == "pt"
            assert vad_filter is True
            return iter(segments), info

    result = WhisperLocal(AudioConfig(), model=FakeModel()).transcribe("audio.wav")
    assert result.text == "Olá"
    assert result.duration_s == 1.2
    assert result.segments[0].confidence == pytest.approx(0.95)


def test_missing_whisper_dependency_reports_optional_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(AudioProviderError, match=r"\.\[whisper\]"):
        WhisperLocal(AudioConfig())


def test_registry_constructs_local_provider_and_reports_missing_optional_sdk(monkeypatch):
    assert build_text_analytics("local", AudioConfig()).name == "local_lexicon"
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(AudioProviderError, match=r"\.\[aws\]"):
        build_speech_to_text("aws", AudioConfig())
