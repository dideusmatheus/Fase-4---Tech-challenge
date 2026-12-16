"""Orquestra a Etapa 1 (análise de vídeo de fisioterapia) de ponta a ponta."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medmonitor.alerts.channels import ConsoleChannel, JsonlChannel
from medmonitor.alerts.engine import AlertBuildResult, AlertEngine
from medmonitor.config.settings import Settings
from medmonitor.core.formatting import SEVERITY_ICON, fmt
from medmonitor.core.models import AnomalyEvent, Severity
from medmonitor.pipelines.console import StageTracker, banner, quiet_native_stderr, relative, row
from medmonitor.video.angles import build_angle_series, choose_side
from medmonitor.video.annotate import draw_detections, draw_live, write_annotated_video
from medmonitor.video.deviations import Deviation, evaluate_exercise, evaluate_scene
from medmonitor.video.events import to_events
from medmonitor.video.objects import ObjectDetector, find_absences, summarize_scene
from medmonitor.video.pose import PoseEstimator, ensure_model
from medmonitor.video.reader import iter_frames, read_info
from medmonitor.video.repetitions import detect_pauses, detect_repetitions
from medmonitor.video.viewer import LiveViewer
from medmonitor.video.report import build_summary, plot_angles, write_video_outputs
from medmonitor.video.results import ExerciseResult

TOTAL_STAGES = 8
_OUTPUT_LABEL = {
    "report": "📄 Relatório técnico (abra este)",
    "desvios": "📊 Desvios (CSV)",
    "alerts": "🗂️  Alertas (JSONL)",
    "summary": "🧾 Resumo (JSON)",
    "plot": "📈 Gráfico dos ângulos",
    "video": "🎞️  Vídeo anotado",
}


@dataclass
class VideoPipelineResult:
    results: list[ExerciseResult]
    deviations: list[Deviation]
    events: list[AnomalyEvent]
    alert_result: AlertBuildResult
    outputs: dict[str, Path]


class VideoAnalysisPipeline:
    def __init__(
        self, settings: Settings, annotate: bool = True, replay_delay: float = 0.0, show: bool = False
    ):
        self.settings = settings
        self.show = show
        self.annotate = annotate
        self.replay_delay = replay_delay
        self._stages = StageTracker(TOTAL_STAGES)

    def run(self) -> VideoPipelineResult:
        started = time.perf_counter()
        s, cfg = self.settings, self.settings.video
        video_path = s.paths.videos_dir / cfg.video_name
        out_dir = s.paths.video_output_dir
        banner("🎬 ETAPA 1 - ANÁLISE DE VÍDEO", "Pose (MediaPipe)  |  Objetos (YOLOv8)  |  Desvios e alertas")

        with self._stages.stage("📦", "VÍDEO E MODELOS", "Confere o vídeo e os modelos de IA (baixa o que faltar)"):
            info = read_info(video_path)
            pose_model, downloaded = ensure_model(s.paths.models_dir / cfg.pose_model_name, cfg.pose_model_url)
            row("Vídeo", f"{relative(video_path)} ({info.width}x{info.height}, {info.fps:.0f} fps, {info.duration_s:.0f} s)")
            row("Modelo de pose", f"{pose_model.name} ({'baixado agora' if downloaded else 'já disponível'})")
            row("Exercícios a analisar", ", ".join(f"{e.key} ({e.start_s:.0f}-{e.end_s:.0f} s)" for e in cfg.exercises))

        viewer = LiveViewer(self.show)
        if self.show and viewer.error:
            print(f"   ⚠️  Sem janela de vídeo neste ambiente ({viewer.error}); seguindo sem exibir.")
        poses_by_exercise = {}
        with self._stages.stage("🦴", "POSE", f"Localiza quadril, joelho e tornozelo (1 a cada {cfg.frame_stride} quadros)"):
            print("   🦴 Estimando a pose em cada exercício...")
            for spec in cfg.exercises:
                # um estimador por exercício: o rastreamento não atravessa o salto entre trechos
                with quiet_native_stderr(), PoseEstimator(
                    pose_model, cfg.min_visibility, cfg.min_brightness, cfg.out_of_frame_margin,
                    cfg.cut_threshold,
                ) as estimator:
                    poses = poses_by_exercise[spec.key] = []
                    for frame in iter_frames(video_path, spec.start_s, spec.end_s, cfg.frame_stride):
                        poses.append(estimator.estimate(frame))
                        viewer.show(draw_live(frame.image, poses[-1], spec, cfg.min_visibility))
                    found = sum(p.landmarks is not None for p in poses)
                    row(f"Exercício {spec.key}", f"{fmt(len(poses))} quadros | pessoa detectada em {found / len(poses):.0%}")

        results: list[ExerciseResult] = []
        with self._stages.stage("📐", "ÂNGULOS E REPETIÇÕES", "Ângulo do joelho, repetições e pausas de cada exercício"):
            for spec in cfg.exercises:
                poses = poses_by_exercise[spec.key]
                side = spec.side or choose_side(poses, cfg.min_visibility)
                series = build_angle_series(
                    poses, side, cfg.min_visibility, cfg.smoothing_window, cfg.cut_jump_deg
                )
                # exercício estático não tem repetições nem pausas: o joelho deve só ficar estendido
                dynamic = spec.kind == "dynamic"
                repetitions = detect_repetitions(series, cfg.min_rep_amplitude_deg) if dynamic else []
                pauses = detect_pauses(series, cfg.pause_tolerance_deg, cfg.min_pause_seconds) if dynamic else []
                results.append(ExerciseResult(spec, side, poses, series, repetitions, pauses, []))
                detail = f"{len(repetitions)} repetições | {len(pauses)} pausas" if dynamic else "estático"
                row(f"Exercício {spec.key} (perna {side})", f"{detail} | joelho {np.nanmin(series.angle_deg):.0f}° a {np.nanmax(series.angle_deg):.0f}°")

        with self._stages.stage("🧍", "CENA (YOLOv8)", "Confirma a presença do paciente e os objetos do ambiente"):
            detector = ObjectDetector(s.paths.models_dir / cfg.yolo_model, cfg.yolo_confidence)
            stride = max(1, round(cfg.yolo_stride_seconds * info.fps))
            samples, absences = [], []
            for spec in cfg.exercises:  # só os trechos de exercício; o resto do vídeo não é a sessão
                segment = []
                for frame in iter_frames(video_path, spec.start_s, spec.end_s, stride):
                    segment.append(detector.detect(frame))
                    viewer.show(draw_detections(frame.image, segment[-1], frame.time_s))
                absences += find_absences(segment, cfg.patient_missing_seconds)
                samples += segment
            scene = summarize_scene(samples)
            row("Amostras analisadas", f"{fmt(scene['amostras'])} (1 por segundo)")
            row("Paciente em cena", f"{scene['amostras_com_pessoa']}/{scene['amostras']} amostras | {len(absences)} ausências")
            row("Objetos vistos", str(scene["objetos"] or "nenhum"))

        with self._stages.stage("⚠️ ", "DESVIOS", "Compara com o padrão esperado de cada exercício"):
            checked = []
            for result in results:
                devs = evaluate_exercise(result.spec, result.series, result.repetitions, result.pauses, cfg)
                checked.append(ExerciseResult(**{**result.__dict__, "deviations": devs}))
                row(f"Exercício {result.spec.key}", f"{len(devs)} desvio(s)")
                for d in devs:
                    print(f"      {SEVERITY_ICON[d.severity]} {d.start_s:.0f}-{d.end_s:.0f} s  {d.description}")
            results = checked
            deviations = [d for r in results for d in r.deviations] + evaluate_scene(absences)
            row("Total de desvios", str(len(deviations)))

        events = to_events(deviations, cfg)
        with self._stages.stage("🚨", "ALERTAS PARA A EQUIPE", "Mesmo motor de alertas da Etapa 3 (modalidade vídeo)"):
            engine = AlertEngine(
                s.alerts,
                [ConsoleChannel(Severity.MEDIUM, s.alerts.console_max_alerts), JsonlChannel(out_dir / "alerts.jsonl")],
            )
            alert_result = engine.build_alerts(events)
            row("Desvios (eventos)", f"{len(events):>3}")
            row("- baixa severidade (só observação)", f"{'-' + str(alert_result.below_threshold):>3}")
            row("- repetidos (já cobertos por um alerta)", f"{'-' + str(alert_result.suppressed):>3}")
            row("= ALERTAS GERADOS", f"{len(alert_result.alerts):>3}")
            by_severity = Counter(a.event.severity for a in alert_result.alerts)
            if by_severity:
                row("     por severidade", "  ".join(
                    f"{SEVERITY_ICON[sev]} {sev.label} {by_severity[sev]}" for sev in sorted(Severity, reverse=True) if by_severity[sev]))
            if alert_result.alerts:
                print("   📣 Enviando os alertas (em ordem cronológica):")
            engine.dispatch(alert_result.alerts, self.replay_delay)

        annotated_path = None
        with self._stages.stage("🎞️ ", "VÍDEO ANOTADO", "Desenha perna, ângulo, repetições e desvios nos quadros"):
            if self.annotate:
                annotated_path = out_dir / "exercicio_anotado.mp4"
                frames = write_annotated_video(video_path, annotated_path, results, cfg.frame_stride, on_frame=viewer.show)
                row("Quadros escritos", fmt(frames))
            else:
                print("   ⏭️  Pulado (--no-video)")

        viewer.close()
        with self._stages.stage("📄", "RELATÓRIO", "Salva o relatório técnico, as tabelas e o gráfico"):
            plot_path = plot_angles(results, out_dir / "angulos.png")
            summary = build_summary(results, scene, info, cfg, events, alert_result, time.perf_counter() - started)
            outputs = write_video_outputs(out_dir, results, deviations, summary, alert_result, plot_path, annotated_path)
            outputs["alerts"], outputs["plot"] = out_dir / "alerts.jsonl", plot_path
            if annotated_path:
                outputs["video"] = annotated_path
            for key in ("report", "desvios", "alerts", "summary", "plot", "video"):
                if key in outputs:
                    row(_OUTPUT_LABEL[key], relative(outputs[key]), width=36)

        print()
        banner(
            f"🎉 CONCLUÍDO em {time.perf_counter() - started:.1f}s  -  {len(alert_result.alerts)} alerta(s)",
            f"Relatório: {relative(outputs['report'])}",
        )
        return VideoPipelineResult(results, deviations, events, alert_result, outputs)

