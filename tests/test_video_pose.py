import pytest

from medmonitor.video.pose import LEG_JOINTS, ensure_model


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
