import pytest

import numpy as np

from medmonitor.video.pose import LEG_JOINTS, ensure_model, mask_out_of_frame


def test_leg_joints_use_blazepose_indices():
    assert LEG_JOINTS["esquerda"] == (23, 25, 27)
    assert LEG_JOINTS["direita"] == (24, 26, 28)


def test_ensure_model_does_not_download_when_file_exists(tmp_path):
    model = tmp_path / "modelo.task"
    model.write_bytes(b"conteudo")
    path, downloaded = ensure_model(model, "http://invalido.local/modelo.task")
    assert path == model
    assert downloaded is False


def test_ensure_model_raises_when_download_fails(tmp_path):
    with pytest.raises(Exception):
        ensure_model(tmp_path / "x" / "modelo.task", "http://invalido.local/modelo.task")


def test_mask_out_of_frame_zeroes_visibility_only_outside():
    landmarks = np.array([[10, 10, 0.9], [100, 50, 0.9], [50, 130, 0.9], [-5, 20, 0.9]], dtype=float)
    masked = mask_out_of_frame(landmarks, width=100, height=120)
    assert masked[:, 2].tolist() == [0.9, 0.9, 0.0, 0.0]
    assert landmarks[2, 2] == 0.9  # não altera o original


def test_mask_out_of_frame_tolerates_small_overshoot_with_margin():
    landmarks = np.array([[50, 130, 0.9], [50, 200, 0.9]], dtype=float)  # 10 px e 80 px abaixo de 120
    masked = mask_out_of_frame(landmarks, width=100, height=120, margin=0.15)  # tolera 18 px
    assert masked[:, 2].tolist() == [0.9, 0.0]
