import json
import wave
from dataclasses import replace

import numpy as np
import pytest

from medmonitor.audio.ports import TextInsights, Transcript, TranscriptSegment
from medmonitor.audio.providers.local_lexicon import LocalLexicon
from medmonitor.config.settings import AudioConfig, PathsConfig, Settings
from medmonitor.detectors.audio_detector import AudioDetector
from medmonitor.pipelines.audio_pipeline import AudioAnalysisPipeline
from pipeline_etapa2 import parse_args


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
    name = "whisper-local"

    def transcribe(self, audio_path, language="pt-BR"):
        return Transcript(
            text="Estou com falta de ar",
            language=language,
            duration_s=2.0,
            segments=(TranscriptSegment(0.0, 2.0, "Estou com falta de ar", 0.95),),
            provider=self.name,
        )


def _write_wav(path, duration_s=0.25):
    sample_rate = 16_000
    time = np.arange(round(sample_rate * duration_s)) / sample_rate
    samples = (np.sin(2 * np.pi * 180 * time) * 0.2 * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(samples.tobytes())


def test_audio_pipeline_writes_all_outputs_and_reuses_alert_engine(tmp_path):
    audio_path = tmp_path / "consultation.wav"
    audio_path.write_bytes(b"synthetic path for fake analyzer")
    output_dir = tmp_path / "results"
    paths = replace(PathsConfig(), audio_output_dir=output_dir)
    audio_settings = AudioConfig(cloud_enabled=False, nlp_provider="local")
    settings = Settings(paths=paths, audio=audio_settings)
    detector = AudioDetector(
        FakeSpeech(), LocalLexicon(audio_settings), FakeAcoustic(), audio_settings
    )

    result = AudioAnalysisPipeline(settings, detector=detector).run(audio_path)

    assert set(result.outputs) == {
        "report", "transcript", "events", "alerts", "summary", "features"
    }
    assert all(path.is_file() for path in result.outputs.values())
    assert len(result.alert_result.alerts) == 1
    assert "processamento 100% local" in result.outputs["report"].read_text(encoding="utf-8")
    transcript = json.loads(result.outputs["transcript"].read_text(encoding="utf-8"))
    assert transcript["text"] == "Estou com falta de ar"
    assert transcript["segments"][0]["confidence"] == 0.95
    summary = json.loads(result.outputs["summary"].read_text(encoding="utf-8"))
    assert summary["events_by_kind"] == {"critical_term": 1}
    assert result.outputs["alerts"].read_text(encoding="utf-8").count("\n") == 1


def test_default_pipeline_no_cloud_creates_outputs_without_provider_sdks(tmp_path):
    audio_path = tmp_path / "short.wav"
    _write_wav(audio_path)
    output_dir = tmp_path / "outputs"
    settings = Settings(
        paths=replace(PathsConfig(), audio_output_dir=output_dir),
        audio=AudioConfig(
            cloud_enabled=False, speech_provider="aws", nlp_provider="aws"
        ),
    )

    result = AudioAnalysisPipeline(settings).run(audio_path)

    assert result.analysis.transcript is None
    assert result.analysis.privacy_message == "processamento 100% local"
    assert all(path.is_file() for path in result.outputs.values())
    assert result.outputs["alerts"].read_text(encoding="utf-8") == ""


def test_cli_parses_stage_two_flags_and_rejects_remote_provider_with_no_cloud():
    args = parse_args(
        [
            "--audio", "consultation.wav", "--no-cloud", "--provider-speech", "whisper",
            "--language", "pt-BR", "--output-dir", "outputs-test",
        ]
    )
    assert args.no_cloud is True
    assert args.provider_speech == "whisper"
    assert args.output_dir.name == "outputs-test"

    with pytest.raises(SystemExit):
        parse_args(["--audio", "consultation.wav", "--no-cloud", "--provider-nlp", "aws"])
