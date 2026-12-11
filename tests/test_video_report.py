import json
from pathlib import Path

import numpy as np

from medmonitor.alerts.engine import AlertBuildResult
from medmonitor.config.settings import ExerciseSpec, VideoConfig
from medmonitor.core.models import Severity
from medmonitor.video.angles import AngleSeries
from medmonitor.video.deviations import Deviation
from medmonitor.video.reader import VideoInfo
from medmonitor.video.report import build_summary, deviations_frame, plot_angles, write_video_outputs
from medmonitor.video.repetitions import Repetition
from medmonitor.video.results import ExerciseResult


def _result():
    spec = ExerciseSpec("A", "Teste", 0, 10, "dynamic", flexion_target_deg=110, extension_target_deg=165)
    times = np.arange(0, 10, 0.5)
    angles = 120 + 50 * np.cos(times)
    series = AngleSeries("direita", times, angles, angles, np.gradient(angles, times))
    rep = Repetition(1, 0.0, 3.0, 6.0, 70.0, 170.0, 100.0, 90.0)
    dev = Deviation("low_flexion", "A", 0.0, 6.0, Severity.HIGH, 20.0, "Flexão curta", {})
    return ExerciseResult(spec, "direita", [], series, [rep], [], [dev]), dev


def test_report_files_are_written(tmp_path):
    result, dev = _result()
    info = VideoInfo(Path("exercicio.mp4"), 1280, 720, 25.0, 250)
    alerts = AlertBuildResult([], 0, 0)
    summary = build_summary([result], {"amostras": 5, "amostras_com_pessoa": 5, "max_pessoas": 1, "objetos": {}},
                            info, VideoConfig(), [], alerts, 1.2)
    plot = plot_angles([result], tmp_path / "angulos.png")
    files = write_video_outputs(tmp_path, [result], [dev], summary, alerts, plot, None)

    assert plot.exists() and files["desvios"].exists()
    assert json.loads(files["summary"].read_text(encoding="utf-8"))["exercicios"][0]["repeticoes"] == 1
    report = files["report"].read_text(encoding="utf-8")
    assert "Análise de Vídeo" in report and "Flexão curta" in report and "Limitações" in report


def test_deviations_frame_columns():
    _, dev = _result()
    assert list(deviations_frame([dev]).columns)[:3] == ["exercicio", "tipo", "severidade"]
