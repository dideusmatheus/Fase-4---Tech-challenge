"""Estimativa de pose com MediaPipe Pose Landmarker (API `tasks`, 33 pontos)."""

from __future__ import annotations

import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from medmonitor.video.reader import Frame

# Índices dos pontos do modelo BlazePose usados no projeto.
LEFT_HIP, LEFT_KNEE, LEFT_ANKLE = 23, 25, 27
RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE = 24, 26, 28
LEG_JOINTS = {
    "esquerda": (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    "direita": (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
}
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
# pontos que formam cada ângulo (o do meio é a articulação)
JOINTS = {
    "knee": LEG_JOINTS,
    "hip": {
        "esquerda": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
        "direita": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
    },
}
JOINT_NAMES = {"knee": "joelho", "hip": "quadril"}


@dataclass(frozen=True)
class PoseFrame:
    """Pose de um quadro. `landmarks` é (33, 3): x e y em pixels e visibilidade (0 a 1)."""

    index: int
    time_s: float
    landmarks: np.ndarray | None  # None quando nenhuma pessoa foi detectada
    cut: bool = False  # True no primeiro quadro depois de um corte de câmera


def mask_out_of_frame(landmarks: np.ndarray, width: int, height: int, margin: float = 0.0) -> np.ndarray:
    """Zera a visibilidade dos pontos muito fora da imagem (além de `margin` da largura/altura).

    O modelo extrapola pontos cortados pelo quadro; perto da borda é utilizável, longe não.
    """
    dx, dy = margin * width, margin * height
    outside = (
        (landmarks[:, 0] < -dx) | (landmarks[:, 0] > width + dx)
        | (landmarks[:, 1] < -dy) | (landmarks[:, 1] > height + dy)
    )
    masked = landmarks.copy()
    masked[outside, 2] = 0.0
    return masked


def ensure_model(model_path: Path, url: str) -> tuple[Path, bool]:
    """Garante o arquivo do modelo local; baixa se não existir. Devolve (caminho, baixou)."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path, False
    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial = model_path.with_suffix(model_path.suffix + ".part")
    urllib.request.urlretrieve(url, partial)  # noqa: S310 - URL fixa da configuração
    partial.replace(model_path)
    return model_path, True


class PoseEstimator:
    """Envolve o PoseLandmarker em modo vídeo (usa o histórico entre quadros)."""

    def __init__(
        self, model_path: Path, min_confidence: float = 0.5, min_brightness: float = 0.0,
        out_of_frame_margin: float = 0.0, cut_threshold: float = 0.0,
    ):
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._min_brightness = min_brightness
        self._margin = out_of_frame_margin
        self._cut_threshold = cut_threshold
        self._previous: np.ndarray | None = None

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._landmarker.close()

    def _is_cut(self, gray: np.ndarray) -> bool:
        """Compara miniaturas em cinza: uma mudança brusca da imagem inteira é um corte."""
        small = cv2.resize(gray, (64, 36)).astype(float)
        previous, self._previous = self._previous, small
        if not self._cut_threshold or previous is None:
            return False
        return float(np.abs(small - previous).mean()) > self._cut_threshold

    def estimate(self, frame: Frame) -> PoseFrame:
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        cut = self._is_cut(gray)
        if self._min_brightness and gray.mean() < self._min_brightness:
            return PoseFrame(frame.index, frame.time_s, None, cut)  # fade: a pose sairia errada
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(int(frame.time_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return PoseFrame(frame.index, frame.time_s, None, cut)
        height, width = frame.image.shape[:2]
        points = result.pose_landmarks[0]
        landmarks = np.array(
            [[p.x * width, p.y * height, p.visibility] for p in points], dtype=float
        )
        return PoseFrame(frame.index, frame.time_s, mask_out_of_frame(landmarks, width, height, self._margin), cut)

    def estimate_all(self, frames: Iterable[Frame]) -> Iterator[PoseFrame]:
        for frame in frames:
            yield self.estimate(frame)
