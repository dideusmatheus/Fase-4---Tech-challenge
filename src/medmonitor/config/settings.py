"""Configuração central: caminhos, limiares clínicos e parâmetros dos detectores.

Todos os "números mágicos" ficam aqui para ajustar o comportamento sem tocar na lógica.
"""

from __future__ import annotations

import os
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
    output_dir: Path = PROJECT_ROOT / "outputs" / "etapa3"
    video_output_dir: Path = PROJECT_ROOT / "outputs" / "etapa1"
    audio_output_dir: Path = PROJECT_ROOT / "outputs" / "etapa2"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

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


# ---------------------------------------------------------------------------- vídeo
@dataclass(frozen=True)
class ExerciseSpec:
    """Um exercício dentro do vídeo e o padrão esperado para o ângulo da articulação.

    Joelho: quadril-joelho-tornozelo. Quadril: ombro-quadril-joelho. ~180 graus = estendido.
    """

    key: str
    label: str
    start_s: float
    end_s: float
    kind: str  # "dynamic" (repetições com flexão/extensão) ou "static" (joelho deve ficar estendido)
    flexion_target_deg: float | None = None  # no pico de flexão o ângulo deve ser <= este valor
    extension_target_deg: float | None = None  # na extensão o ângulo deve ser >= este valor
    side: str | None = None  # força a perna analisada ("esquerda"/"direita"); None = a mais visível
    joint: str = "knee"  # articulação avaliada pelas regras: "knee" ou "hip"
    count_joint: str | None = None  # articulação que conta repetições, se diferente da avaliada
    rep_at: str = "flexion"  # a repetição é contada no pico de "flexion" ou de "extension"
    min_amplitude_deg: float | None = None  # None = VideoConfig.min_rep_amplitude_deg


# Trechos conforme docs/video_exploracao.md (tempos aproximados), validados nos quadros do vídeo.
# A perna é fixada em todos para o contador ao vivo e o resultado final usarem o mesmo lado.
DEFAULT_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("A", "Agachamento na cadeira", 106, 166, "dynamic",
                 flexion_target_deg=100, extension_target_deg=160, side="esquerda"),
    # quem se move é o quadril da perna de apoio; a outra vai para trás alinhada ao tronco
    ExerciseSpec("B", "Levantamento terra em uma perna", 316, 377, "dynamic",
                 flexion_target_deg=130, extension_target_deg=150, side="esquerda", joint="hip"),
    # até 420 s são as duas pernas; cada subida do quadril conta uma repetição
    ExerciseSpec("C", "Ponte de glúteos", 390, 420, "dynamic",
                 flexion_target_deg=145, extension_target_deg=160, side="esquerda", joint="hip",
                 rep_at="extension", min_amplitude_deg=25),
    # o joelho deve ficar estendido; as elevações são contadas pelo quadril
    ExerciseSpec("D", "Elevação da perna estendida", 600, 656, "static",
                 extension_target_deg=160, side="esquerda", count_joint="hip", min_amplitude_deg=25),
)


@dataclass(frozen=True)
class VideoConfig:
    video_name: str = "exercicio2.mp4"
    patient_id: int = 9_000_001  # paciente de demonstração (simulado), usado nos alertas
    # Instante simulado em que a sessão de fisioterapia começa: o vídeo não traz data real.
    recording_start: pd.Timestamp = pd.Timestamp("2026-01-15 10:00:00")
    exercises: tuple[ExerciseSpec, ...] = DEFAULT_EXERCISES
    # pose (MediaPipe Pose Landmarker)
    pose_model_name: str = "pose_landmarker_full.task"
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    )
    frame_stride: int = 2  # analisa 1 a cada N quadros (25 fps -> 12,5 fps)
    min_visibility: float = 0.5  # pontos abaixo disso são considerados não detectados
    # Pontos além desta fração da imagem (para fora do quadro) são descartados; perto da borda o modelo
    # extrapola e o ângulo é aproximado, mas utilizável.
    out_of_frame_margin: float = 0.15
    # Corte de câmera: diferença média entre quadros (0-255). Movimento fica abaixo de 7; cortes, acima de 20.
    cut_threshold: float = 15.0
    cut_jump_deg: float = 20.0  # salto do ângulo num corte que invalida a repetição
    min_brightness: float = 100.0  # quadros mais escuros (fade/corte; normal ~165) não são analisados
    smoothing_window: int = 5  # janela (em amostras) da mediana que suaviza o ângulo
    # repetições e pausas
    min_rep_amplitude_deg: float = 35.0  # variação mínima do ângulo para contar uma repetição
    max_pause_seconds: float = 8.0  # pausa maior que isso vira desvio
    pause_tolerance_deg: float = 6.0  # variação máxima do ângulo para considerar o joelho parado
    min_pause_seconds: float = 2.0  # parado por pelo menos isso conta como pausa
    # Repetições normais do vídeo chegam a ~195 graus/s; acima de 220 é movimento brusco.
    max_angular_velocity_deg_s: float = 220.0
    extension_tolerance_deg: float = 10.0  # folga abaixo da extensão alvo antes de apontar desvio
    static_extension_tolerance_deg: float = 15.0  # exercício estático: queda tolerada na extensão
    static_break_seconds: float = 2.0  # tempo abaixo da tolerância para considerar que perdeu a posição
    fatigue_amplitude_drop: float = 0.20  # queda de amplitude entre primeiras e últimas repetições
    min_reps_for_fatigue: int = 3
    # YOLOv8 (objetos e área crítica)
    yolo_model: str = "yolov8n.pt"
    yolo_confidence: float = 0.4
    yolo_stride_seconds: float = 1.0  # roda o detector 1 vez por segundo
    patient_missing_seconds: float = 3.0  # paciente fora de cena por mais que isso vira desvio


# --------------------------------------------------------------------------- áudio
@dataclass(frozen=True)
class AudioConfig:
    speech_provider: str = "aws"
    nlp_provider: str = "aws"
    region: str = "us-east-1"
    bucket: str = ""
    language: str = "pt-BR"
    use_medical: bool = False
    use_nlp: bool = True
    cloud_enabled: bool = True
    min_cloud_seconds: float = 30.0
    vocabulary_name: str | None = None
    whisper_model: str = "small"
    timeout_s: float = 300.0
    poll_interval_s: float = 1.0
    patient_id: int = 9_000_002
    recording_start: pd.Timestamp = pd.Timestamp("2026-01-15 11:00:00")
    frame_seconds: float = 0.03
    silence_rms: float = 0.008
    low_energy_rms: float = 0.018
    fatigue_pause_ratio: float = 0.35
    fatigue_pause_seconds: float = 0.8
    fatigue_voiced_ratio: float = 0.45
    fatigue_f0_variability: float = 0.18
    fatigue_speech_rate: float = 90.0
    respiratory_pause_rate: float = 12.0
    respiratory_pause_ratio: float = 0.25
    respiratory_shimmer_percent: float = 12.0
    minimum_quality_seconds: float = 1.0

    @classmethod
    def from_env(cls) -> AudioConfig:
        def boolean(name: str, default: bool) -> bool:
            value = os.getenv(name)
            if value is None:
                return default
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{name} deve ser um valor booleano (true/false).")

        def number(name: str, default: float) -> float:
            value = os.getenv(name)
            return default if value is None else float(value)

        return cls(
            speech_provider=os.getenv("AUDIO_PROVIDER_SPEECH", "aws"),
            nlp_provider=os.getenv("AUDIO_PROVIDER_NLP", "aws"),
            region=os.getenv("AUDIO_REGION") or "us-east-1",
            bucket=os.getenv("AUDIO_BUCKET", ""),
            language=os.getenv("AUDIO_LANGUAGE", "pt-BR"),
            use_medical=boolean("AUDIO_USE_MEDICAL", False),
            use_nlp=boolean("AUDIO_USE_NLP", True),
            cloud_enabled=boolean("AUDIO_CLOUD_ENABLED", True),
            min_cloud_seconds=number("AUDIO_MIN_CLOUD_SECONDS", 30.0),
            vocabulary_name=os.getenv("AUDIO_VOCABULARY_NAME") or None,
            whisper_model=os.getenv("AUDIO_WHISPER_MODEL", "small"),
            timeout_s=number("AUDIO_TIMEOUT_SECONDS", 300.0),
            poll_interval_s=number("AUDIO_POLL_INTERVAL_SECONDS", 1.0),
            frame_seconds=number("AUDIO_FRAME_SECONDS", 0.03),
            silence_rms=number("AUDIO_SILENCE_RMS", 0.008),
            low_energy_rms=number("AUDIO_LOW_ENERGY_RMS", 0.018),
            fatigue_pause_ratio=number("AUDIO_FATIGUE_PAUSE_RATIO", 0.35),
            fatigue_pause_seconds=number("AUDIO_FATIGUE_PAUSE_SECONDS", 0.8),
            fatigue_voiced_ratio=number("AUDIO_FATIGUE_VOICED_RATIO", 0.45),
            fatigue_f0_variability=number("AUDIO_FATIGUE_F0_VARIABILITY", 0.18),
            fatigue_speech_rate=number("AUDIO_FATIGUE_SPEECH_RATE", 90.0),
            respiratory_pause_rate=number("AUDIO_RESPIRATORY_PAUSE_RATE", 12.0),
            respiratory_pause_ratio=number("AUDIO_RESPIRATORY_PAUSE_RATIO", 0.25),
            respiratory_shimmer_percent=number("AUDIO_RESPIRATORY_SHIMMER_PERCENT", 12.0),
            minimum_quality_seconds=number("AUDIO_MINIMUM_QUALITY_SECONDS", 1.0),
        )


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
        default_factory=lambda: {
            Modality.PRESCRIPTION: ("Farmácia clínica",),
            Modality.VIDEO: ("Fisioterapia",),
        }
    )


@dataclass(frozen=True)
class Settings:
    paths: PathsConfig = field(default_factory=PathsConfig)
    vitals: VitalsConfig = field(default_factory=VitalsConfig)
    prescriptions: PrescriptionConfig = field(default_factory=PrescriptionConfig)
    movement: MovementConfig = field(default_factory=MovementConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
