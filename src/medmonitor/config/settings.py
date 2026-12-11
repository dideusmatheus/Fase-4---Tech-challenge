"""Configuração central: caminhos, limiares clínicos e parâmetros dos detectores.

Todos os "números mágicos" ficam aqui para ajustar o comportamento sem tocar na lógica.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from medmonitor.core.models import Modality, Severity

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MIMIC_DEMO_URL = "https://physionet.org/content/mimic-iv-demo/get-zip/2.2/"
MIMIC_DEMO_DIRNAME = "mimic-iv-clinical-database-demo-2.2"


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "outputs" / "etapa1"

    @property
    def zip_path(self) -> Path:
        return self.data_dir / "mimic-iv-demo-2.2.zip"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def dataset_root(self) -> Path:
        return self.raw_dir / MIMIC_DEMO_DIRNAME


# --------------------------------------------------------------------------- vitais
@dataclass(frozen=True)
class SignalSpec:
    """Definição de um sinal vital: itens do MIMIC, faixa plausível e limiares clínicos."""

    name: str
    label: str
    unit: str
    itemids: tuple[int, ...]  # em ordem de prioridade (ex.: arterial antes de não invasivo)
    plausible: tuple[float, float]  # fora disso é artefato de medição, não anomalia
    warn_low: float | None = None
    crit_low: float | None = None
    warn_high: float | None = None
    crit_high: float | None = None
    min_scale: float = 1.0  # piso do desvio robusto no z-score


DEFAULT_SIGNALS: dict[str, SignalSpec] = {
    s.name: s
    for s in (
        SignalSpec("hr", "Frequência cardíaca", "bpm", (220045,), (20, 250),
                   warn_low=50, crit_low=40, warn_high=120, crit_high=140, min_scale=4.0),
        SignalSpec("sbp", "Pressão sistólica", "mmHg", (220050, 220179), (40, 300),
                   warn_low=90, crit_low=80, warn_high=180, crit_high=200, min_scale=8.0),
        SignalSpec("dbp", "Pressão diastólica", "mmHg", (220051, 220180), (20, 200),
                   warn_low=40, crit_low=30, warn_high=110, crit_high=120, min_scale=6.0),
        SignalSpec("spo2", "Saturação de O2", "%", (220277,), (50, 100),
                   warn_low=92, crit_low=88, min_scale=1.5),
        SignalSpec("rr", "Frequência respiratória", "irpm", (220210,), (2, 60),
                   warn_low=8, crit_low=6, warn_high=30, crit_high=35, min_scale=3.0),
    )
}


@dataclass(frozen=True)
class VitalsConfig:
    signals: dict[str, SignalSpec] = field(default_factory=lambda: dict(DEFAULT_SIGNALS))
    episode_gap: pd.Timedelta = pd.Timedelta(hours=4)  # funde episódios intermitentes
    # leituras alteradas no episódio: 1 = observação, 2 = média, >= persistence_points = alta
    persistence_points: int = 3
    # z-score robusto contra a linha de base do próprio paciente
    zscore_window: int = 24
    zscore_min_periods: int = 8
    zscore_threshold: float = 5.0
    zscore_strong: float = 8.0
    # Isolation Forest multivariado (combinações atípicas entre sinais)
    iforest_contamination: float = 0.01
    iforest_trees: int = 200
    iforest_min_rows: int = 300
    iforest_ffill_hours: int = 2
    random_state: int = 42


# --------------------------------------------------------------------- prescrições
@dataclass(frozen=True)
class PrescriptionConfig:
    jump_ratio: float = 2.0  # dose >= 2x ou <= 1/2 da ordem anterior vira evento
    # Degraus de severidade por magnitude do salto. Medicamentos de alta vigilância
    # sobem de degrau antes; a dose de insulina, p.ex., varia por desenho com a glicemia.
    alert_jump_ratio: float = 3.0
    strong_jump_ratio: float = 5.0
    critical_jump_ratio: float = 10.0
    outlier_z: float = 4.0
    outlier_min_orders: int = 30
    outlier_min_scale: float = 0.4  # em log(dose)
    # Em PCA/infusão contínua/epidural o campo de dose traz o conteúdo da bolsa, não a dose
    # administrada; comparar com bolus gera saltos que não existem clinicamente.
    infusion_routes: tuple[str, ...] = ("IVPCA", "IV DRIP", "ED")
    burst_min_new_drugs: int = 10
    burst_z: float = 4.5
    # Medicamentos de alta vigilância (inspirado na lista ISMP): escalam a severidade
    high_alert_drugs: tuple[str, ...] = (
        "insulin", "heparin", "warfarin", "enoxaparin", "morphine", "hydromorphone",
        "fentanyl", "oxycodone", "methadone", "midazolam", "lorazepam", "propofol",
        "dexmedetomidine", "norepinephrine", "epinephrine", "vasopressin", "phenylephrine",
        "dopamine", "amiodarone", "digoxin", "potassium chloride", "magnesium sulfate",
        "nitroglycerin", "diltiazem",
    )


# ------------------------------------------------------------------- movimentação
@dataclass(frozen=True)
class MovementConfig:
    reposition_max_gap_hours: float = 8.0  # ~4x o intervalo padrão de reposicionamento (2h)
    severe_gap_hours: float = 12.0
    min_reposition_records: int = 6  # estadias pouco documentadas não entram na regra
    mobility_drop_levels: int = 2  # queda na escala JH-HLM que vira evento
    mobility_alert_drop: int = 3  # queda que vira alerta (menos que isso é observação)
    mobility_compare_hours: float = 24.0
    burst_bucket_minutes: int = 15
    burst_window_hours: float = 1.0
    burst_min_buckets: int = 4


# ------------------------------------------------------------------------ alertas
@dataclass(frozen=True)
class AlertConfig:
    min_severity: Severity = Severity.MEDIUM  # abaixo disso vira observação, não alerta
    correlation_window: pd.Timedelta = pd.Timedelta(hours=2)
    console_min_severity: Severity = Severity.CRITICAL
    console_max_alerts: int = 8
    recipients_by_severity: dict[Severity, tuple[str, ...]] = field(
        default_factory=lambda: {
            Severity.MEDIUM: ("Enfermagem",),
            Severity.HIGH: ("Enfermagem", "Médico plantonista"),
            Severity.CRITICAL: ("Médico plantonista", "Enfermagem", "Coordenação clínica"),
        }
    )
    extra_recipients_by_modality: dict[Modality, tuple[str, ...]] = field(
        default_factory=lambda: {Modality.PRESCRIPTION: ("Farmácia clínica",)}
    )


@dataclass(frozen=True)
class Settings:
    paths: PathsConfig = field(default_factory=PathsConfig)
    vitals: VitalsConfig = field(default_factory=VitalsConfig)
    prescriptions: PrescriptionConfig = field(default_factory=PrescriptionConfig)
    movement: MovementConfig = field(default_factory=MovementConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
