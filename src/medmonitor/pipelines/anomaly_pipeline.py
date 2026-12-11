"""Orquestra a Etapa 3 (detecção de anomalias) de ponta a ponta."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from medmonitor.alerts.channels import ConsoleChannel, JsonlChannel
from medmonitor.alerts.engine import AlertBuildResult, AlertEngine
from medmonitor.config.settings import PROJECT_ROOT, Settings
from medmonitor.core.formatting import SEVERITY_ICON, fmt
from medmonitor.core.interfaces import AnomalyDetector
from medmonitor.core.models import AnomalyEvent, Modality, Severity
from medmonitor.data.dataset import ensure_dataset
from medmonitor.data.mimic_loader import MimicLoader
from medmonitor.detectors.movement_detector import MovementDetector
from medmonitor.detectors.prescription_detector import PrescriptionDetector
from medmonitor.detectors.vitals_multivariate import IsolationForestDetector
from medmonitor.detectors.vitals_rules import ClinicalRangeDetector
from medmonitor.detectors.vitals_zscore import RobustZScoreDetector
from medmonitor.preprocessing.movement import MOVEMENT_ITEMIDS, build_movement_frame
from medmonitor.preprocessing.prescriptions import build_prescriptions_frame
from medmonitor.preprocessing.vitals import build_vitals_frame, vital_itemids
from medmonitor.reporting.labels import kind_label
from medmonitor.reporting.plots import plot_top_patients
from medmonitor.reporting.writer import write_outputs

TOTAL_STAGES = 8
WIDTH = 78
COLUMN = 54  # largura da coluna de rótulos nas linhas "rótulo ... valor"

_MODALITY_LABEL = {
    Modality.VITALS: "Sinais vitais",
    Modality.PRESCRIPTION: "Prescrições",
    Modality.MOVEMENT: "Movimentação",
}
_OUTPUT_LABEL = {
    "report": "📄 Relatório técnico (abra este)",
    "anomalies": "📊 Todos os eventos (CSV)",
    "alerts": "🗂️  Todos os alertas (JSONL)",
    "summary": "🧾 Resumo (JSON)",
}


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _row(label: str, value: str, width: int = COLUMN) -> None:
    print(f"   {label:<{width}}{value}")


@dataclass
class PipelineResult:
    events: list[AnomalyEvent]
    alert_result: AlertBuildResult
    outputs: dict[str, Path]
    plots: list[Path]


class AnomalyDetectionPipeline:
    def __init__(self, settings: Settings, replay_delay: float = 0.0, make_plots: bool = True):
        self.settings = settings
        self.replay_delay = replay_delay
        self.make_plots = make_plots
        self._stage_number = 0

    # ------------------------------------------------------------------ execução
    def run(self) -> PipelineResult:
        started = time.perf_counter()
        s = self.settings
        print("=" * WIDTH)
        print(" 🏥 ETAPA 3 - DETECÇÃO DE ANOMALIAS")
        print("    Sinais vitais  |  Prescrições  |  Movimentação do paciente")
        print("=" * WIDTH)

        with self._stage("📦", "DATASET", "Confere se o MIMIC-IV Demo (100 pacientes de UTI) está no disco"):
            root, downloaded = ensure_dataset(s.paths)
            status = "Baixado agora e verificado" if downloaded else "Já disponível em"
            print(f"   ✅ {status}: {_relative(root)}")
            loader = MimicLoader(root)

        with self._stage("📂", "CARREGAR DADOS", "Lê só as colunas e os itens que a análise usa"):
            print("   📂 Carregando dados brutos...")
            chartevents = loader.chartevents(vital_itemids(s.vitals.signals) + MOVEMENT_ITEMIDS)
            prescriptions_raw = loader.prescriptions()
            _row("Registros de UTI (sinais vitais e movimento)", f"{fmt(len(chartevents)):>6}")
            _row("Ordens de medicamentos (prescrições)", f"{fmt(len(prescriptions_raw)):>6}")

        with self._stage("🧹", "PRÉ-PROCESSAMENTO", "Descarta artefatos e padroniza os dados de cada área"):
            vitals, vitals_stats = build_vitals_frame(chartevents, s.vitals.signals)
            rx, rx_stats = build_prescriptions_frame(prescriptions_raw)
            movement, movement_stats = build_movement_frame(chartevents)
            _row("Sinais vitais", f"{fmt(vitals_stats['records'])} leituras válidas")
            print(
                f"      {fmt(vitals_stats['dropped_implausible'])} descartadas por serem impossíveis "
                f"(ex.: FC 0) | {fmt(vitals_stats['stays'])} internações de UTI"
            )
            _row("Prescrições", f"{fmt(rx_stats['records'])} ordens válidas")
            print(
                f"      {fmt(rx_stats['admissions'])} internações | {fmt(rx_stats['non_numeric_dose'])} "
                "ordens sem dose numérica (fora da análise de dose)"
            )
            _row("Movimentação", f"{fmt(movement_stats['records'])} registros")
            print(
                f"      {fmt(movement_stats['reposition'])} reposicionamentos | "
                f"{fmt(movement_stats['mobility'])} níveis de mobilidade | "
                f"{fmt(movement_stats['stays'])} internações"
            )
            data_stats = {"vitals": vitals_stats, "prescriptions": rx_stats, "movement": movement_stats}

        events: list[AnomalyEvent] = []
        with self._stage(
            "🩺", "SINAIS VITAIS",
            "FC, pressão, SpO2 e FR: faixa clínica, linha de base do paciente e padrões combinados",
        ):
            events += self._run_detectors(
                vitals,
                [
                    ClinicalRangeDetector(s.vitals),
                    RobustZScoreDetector(s.vitals),
                    IsolationForestDetector(s.vitals),
                ],
            )

        with self._stage("💊", "PRESCRIÇÕES", "Saltos de dose, doses atípicas e mudanças bruscas no tratamento"):
            events += self._run_detectors(rx, [PrescriptionDetector(s.prescriptions)])

        with self._stage("🚶", "MOVIMENTAÇÃO", "Tempo sem reposicionamento, queda de mobilidade e agitação"):
            events += self._run_detectors(movement, [MovementDetector(s.movement)])

        with self._stage("🚨", "ALERTAS PARA A EQUIPE MÉDICA", "Filtra por severidade, remove repetidos e notifica"):
            engine = AlertEngine(
                s.alerts,
                [
                    ConsoleChannel(s.alerts.console_min_severity, s.alerts.console_max_alerts),
                    JsonlChannel(s.paths.output_dir / "alerts.jsonl"),
                ],
            )
            alert_result = engine.build_alerts(events)
            self._print_alert_summary(events, alert_result)
            print()
            print(
                f"   📣 Enviando os alertas de severidade {s.alerts.console_min_severity.label} "
                "(em ordem cronológica):"
            )
            engine.dispatch(alert_result.alerts, self.replay_delay)

        with self._stage("📄", "RELATÓRIO E GRÁFICOS", "Salva o relatório técnico, as tabelas e os gráficos"):
            plots = (
                plot_top_patients(vitals, events, s.vitals.signals, s.paths.output_dir)
                if self.make_plots
                else []
            )
            outputs = write_outputs(s.paths.output_dir, events, alert_result, data_stats, plots)
            outputs["alerts"] = s.paths.output_dir / "alerts.jsonl"
            for key in ("report", "anomalies", "alerts", "summary"):
                _row(_OUTPUT_LABEL[key], _relative(outputs[key]), width=36)
            if plots:
                _row(f"📈 Gráficos ({len(plots)} pacientes)", _relative(plots[0].parent), width=36)

        critical = sum(a.event.severity == Severity.CRITICAL for a in alert_result.alerts)
        print()
        print("=" * WIDTH)
        print(
            f" 🎉 CONCLUÍDO em {time.perf_counter() - started:.1f}s  -  "
            f"{fmt(len(alert_result.alerts))} alertas ({fmt(critical)} críticos)"
        )
        print(f"    Relatório: {_relative(outputs['report'])}")
        print("=" * WIDTH)
        return PipelineResult(events, alert_result, outputs, plots)

    # ------------------------------------------------------------------- helpers
    @staticmethod
    def _run_detectors(data: pd.DataFrame, detectors: list[AnomalyDetector]) -> list[AnomalyEvent]:
        found: list[AnomalyEvent] = []
        for detector in detectors:
            detected = detector.detect(data)
            _row(f"🔎 {detector.title}", f"{fmt(len(detected)):>6} eventos", width=COLUMN - 1)
            if detector.show_breakdown:
                for kind, n in Counter(e.kind for e in detected).most_common():
                    _row(f"     - {kind_label(kind)}", f"{fmt(n):>6}")
            found += detected
        _row("   Total desta etapa", f"{fmt(len(found)):>6} eventos")
        return found

    @staticmethod
    def _print_alert_summary(events: list[AnomalyEvent], result: AlertBuildResult) -> None:
        alerts = result.alerts
        _row("Eventos detectados nas etapas anteriores", f"{fmt(len(events)):>6}")
        _row("- baixa severidade (ficam só como observação)", f"{'-' + fmt(result.below_threshold):>6}")
        _row("- repetidos (já cobertos por um alerta mais grave)", f"{'-' + fmt(result.suppressed):>6}")
        _row("= ALERTAS GERADOS", f"{fmt(len(alerts)):>6}")
        by_severity = Counter(a.event.severity for a in alerts)
        by_modality = Counter(a.event.modality for a in alerts)
        _row(
            "     por severidade",
            "  ".join(
                f"{SEVERITY_ICON[sev]} {sev.label} {fmt(by_severity[sev])}"
                for sev in sorted(Severity, reverse=True)
                if by_severity[sev]
            ),
        )
        _row(
            "     por área",
            "  ".join(
                f"{_MODALITY_LABEL[m]} {fmt(by_modality[m])}" for m in _MODALITY_LABEL if by_modality[m]
            ),
        )

    @contextmanager
    def _stage(self, icon: str, title: str, description: str = "") -> Iterator[None]:
        self._stage_number += 1
        print()
        print("-" * WIDTH)
        print(f"{icon} [{self._stage_number}/{TOTAL_STAGES}] {title}")
        if description:
            print(f"      {description}")
        started = time.perf_counter()
        yield
        print(f"   ⏱️  concluído em {time.perf_counter() - started:.1f}s")
