import cv2
import numpy as np
import pytest

from medmonitor.video.reader import iter_frames, read_info


@pytest.fixture()
def synthetic_video(tmp_path):
    """Vídeo de 3 s a 10 fps em que o valor do pixel cresce a cada quadro."""
    path = tmp_path / "sintetico.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def test_read_info(synthetic_video):
    info = read_info(synthetic_video)
    assert (info.width, info.height) == (64, 48)
    assert info.fps == pytest.approx(10.0)
    assert info.duration_s == pytest.approx(3.0)


def test_iter_frames_respects_range_and_stride(synthetic_video):
    frames = list(iter_frames(synthetic_video, start_s=1.0, end_s=2.0, stride=2))
    assert [f.index for f in frames] == [10, 12, 14, 16, 18]
    assert frames[0].time_s == pytest.approx(1.0)


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_info(tmp_path / "nao_existe.mp4")
