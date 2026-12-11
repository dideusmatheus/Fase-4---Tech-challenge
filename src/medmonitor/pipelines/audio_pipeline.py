"""Orquestra a Etapa 2 e reutiliza o motor de alertas compartilhado."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from medmonitor.alerts.channels import ConsoleChannel, JsonlChannel
from medmonitor.alerts.engine import AlertBuildResult, AlertEngine
from medmonitor.audio.acoustic import LocalAcousticAnalyzer
from medmonitor.audio.registry import build_speech_to_text, build_text_analytics
from medmonitor.audio.results import AudioAnalysisResult
from medmonitor.config.settings import Settings
from medmonitor.core.formatting import fmt
from medmonitor.core.models import AnomalyEvent
from medmonitor.detectors.audio_detector import AudioDetector
from medmonitor.pipelines.console import StageTracker, banner, relative, row
from medmonitor.reporting.audio_writer import write_audio_outputs
from medmonitor.reporting.labels import kind_label

TOTAL_STAGES = 4


@dataclass(frozen=True)
class AudioPipelineResult:
    analysis: AudioAnalysisResult
    alert_result: AlertBuildResult
    outputs: dict[str, Path]


class AudioAnalysisPipeline:
    def __init__(
        self,
        settings: Settings,
        detector: AudioDetector | None = None,
        replay_delay: float = 0.0,
    ):
        self.settings = settings
        self.detector = detector
        self.replay_delay = replay_delay
        self._stages = StageTracker(TOTAL_STAGES)

    def run(self, audio_path: str | Path) -> AudioPipelineResult:
        path = Path(audio_path)
        out_dir = self.settings.paths.audio_output_dir
        banner("🎙️ ETAPA 2 - ANÁLISE DE ÁUDIO", "Acústica local | Transcrição | Termos e alertas")

        with self._stages.stage("📦", "ARQUIVO DE ÁUDIO", "Confere o arquivo fornecido"):
            if not path.is_file():
                raise FileNotFoundError(f"Arquivo de áudio não encontrado: {path}")
            row("Arquivo", relative(path))
            out_dir.mkdir(parents=True, exist_ok=True)

        with self._stages.stage("🔊", "ANÁLISE", "Acústica local e provedores selecionados"):
            detector = self.detector or self._build_detector()
            analysis = detector.analyze(path)
            row("Duração", f"{analysis.duration_s:.2f} s")
            row("Transcrição", analysis.speech_provider)
            row("Análise textual", analysis.nlp_provider)
            row("Privacidade", analysis.privacy_message)

        with self._stages.stage("🚨", "ALERTAS", "Mesmo motor compartilhado pelas demais etapas"):
            channels = [
                ConsoleChannel(
                    self.settings.alerts.console_min_severity,
                    self.settings.alerts.console_max_alerts,
                ),
                JsonlChannel(out_dir / "alerts.jsonl"),
            ]
            engine = AlertEngine(self.settings.alerts, channels)
            alert_result = engine.build_alerts(list(analysis.events))
            row("Eventos", fmt(len(analysis.events)))
            row("Eventos abaixo do limiar", fmt(alert_result.below_threshold))
            row("Eventos redundantes", fmt(alert_result.suppressed))
            row("Alertas", fmt(len(alert_result.alerts)))
            for kind, count in _event_counts(analysis.events).items():
                row(f"   {kind_label(kind)}", fmt(count))
            engine.dispatch(alert_result.alerts, self.replay_delay)

        with self._stages.stage("📄", "RELATÓRIO E ARQUIVOS", "Persiste transcrição, eventos e resumo"):
            outputs = write_audio_outputs(
                out_dir, analysis, alert_result, self.settings.audio
            )
            for key, path in outputs.items():
                row(key, relative(path))

        return AudioPipelineResult(analysis, alert_result, outputs)

    def _build_detector(self) -> AudioDetector:
        audio = self.settings.audio
        if audio.cloud_enabled:
            speech = build_speech_to_text(audio.speech_provider, audio)
            nlp = build_text_analytics(audio.nlp_provider, audio) if audio.use_nlp else None
        else:
            speech = (
                build_speech_to_text("whisper", audio)
                if audio.speech_provider == "whisper"
                else None
            )
            nlp = build_text_analytics("local", audio) if audio.use_nlp else None
        return AudioDetector(speech, nlp, LocalAcousticAnalyzer(audio), audio)


def _event_counts(events: tuple[AnomalyEvent, ...]) -> dict[str, int]:
    result: dict[str, int] = {}
    for event in events:
        result[event.kind] = result.get(event.kind, 0) + 1
    return result
