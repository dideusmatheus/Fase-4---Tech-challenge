import cv2
import numpy as np

from medmonitor.config.settings import ExerciseSpec
from medmonitor.video.annotate import draw_detections, draw_live, write_annotated_video
from medmonitor.video.objects import Detection, SceneSample
from medmonitor.video.pose import PoseFrame
from medmonitor.video.viewer import LiveViewer

SPEC = ExerciseSpec("A", "Teste", 0, 5, "dynamic", flexion_target_deg=110, extension_target_deg=165)


def test_window_is_only_created_when_there_is_a_frame(monkeypatch):
    calls = []
    monkeypatch.setattr(cv2, "imshow", lambda *a: calls.append("imshow"))
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a: calls.append("destroy"))
    viewer = LiveViewer(enabled=True)
    viewer.close()
    assert calls == []
    viewer = LiveViewer(enabled=True)
    viewer.show(np.zeros((72, 128, 3), dtype=np.uint8))
    viewer.close()
    assert calls == ["imshow", "destroy"]


def _pose(angle_visible=True):
    landmarks = np.zeros((33, 3))
    landmarks[[24, 26, 28]] = [(40, 20, 1), (60, 60, 1), (100, 70, 1)]
    if not angle_visible:
        landmarks[[24, 26, 28], 2] = 0.1
    return PoseFrame(0, 1.0, landmarks)


def test_disabled_viewer_does_nothing():
    viewer = LiveViewer(enabled=False)
    viewer.show(np.zeros((10, 10, 3), dtype=np.uint8))
    viewer.close()
    assert not viewer.enabled


def test_draw_live_marks_the_leg_and_keeps_the_original_image():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    out = draw_live(image, _pose(), SPEC, min_visibility=0.5)
    assert out.shape == image.shape and out.any() and not image.any()


def test_draw_live_handles_missing_person_and_hidden_leg():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    assert draw_live(image, PoseFrame(0, 1.0, None), SPEC, 0.5).any()
    assert draw_live(image, _pose(angle_visible=False), SPEC, 0.5).any()


def test_draw_detections_draws_boxes():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    sample = SceneSample(1.0, (Detection("person", 0.9, (10, 10, 80, 100)),))
    out = draw_detections(image, sample, 1.0)
    assert out[50, 10].any()  # borda esquerda da caixa


def test_write_annotated_video_calls_on_frame(tmp_path):
    from medmonitor.video.angles import AngleSeries
    from medmonitor.video.results import ExerciseResult

    video = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(30):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    spec = ExerciseSpec("A", "Teste", 0.0, 2.0, "dynamic", flexion_target_deg=110, extension_target_deg=165)
    series = AngleSeries("direita", np.array([0.0]), np.array([150.0]), np.array([150.0]), np.array([0.0]))
    result = ExerciseResult(spec, "direita", [], series, [], [], [])
    shown = []
    count = write_annotated_video(video, tmp_path / "o.mp4", [result], stride=2, on_frame=shown.append)
    assert count == len(shown) == 10
