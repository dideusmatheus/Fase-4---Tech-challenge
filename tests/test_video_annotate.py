import cv2
import numpy as np

from medmonitor.config.settings import ExerciseSpec
from medmonitor.core.models import Severity
from medmonitor.video.angles import AngleSeries
from medmonitor.video.annotate import _ascii, write_annotated_video
from medmonitor.video.deviations import Deviation
from medmonitor.video.pose import PoseFrame
from medmonitor.video.results import ExerciseResult


def test_ascii_removes_accents_and_degree_symbol():
    assert _ascii("Flexão de 90°") == "Flexao de 90 graus"


def test_writes_one_frame_per_analysed_frame(tmp_path):
    video = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(40):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    spec = ExerciseSpec("A", "Teste", 1.0, 3.0, "dynamic", flexion_target_deg=110, extension_target_deg=165)
    poses = []
    for index in range(10, 30, 2):
        landmarks = np.zeros((33, 3))
        landmarks[[24, 26, 28]] = [(40, 20, 1), (60, 60, 1), (100, 70, 1)]
        poses.append(PoseFrame(index, index / 10, landmarks))
    angles = np.full(len(poses), 120.0)
    series = AngleSeries("direita", np.array([p.time_s for p in poses]), angles, angles, np.zeros(len(poses)))
    deviation = Deviation("low_flexion", "A", 1.5, 2.0, Severity.HIGH, 10, "Flexão curta", {})
    result = ExerciseResult(spec, "direita", poses, series, [], [], [deviation])

    out = tmp_path / "out" / "anotado.mp4"
    assert write_annotated_video(video, out, [result], stride=2) == 10
    assert out.exists() and out.stat().st_size > 0
