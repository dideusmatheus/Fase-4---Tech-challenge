"""Leitura de vídeo com OpenCV, limitada a um trecho e com salto de quadros."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@dataclass(frozen=True)
class Frame:
    index: int
    time_s: float
    image: np.ndarray  # BGR, como o OpenCV entrega


def read_info(path: Path) -> VideoInfo:
    """Lê somente os metadados do vídeo."""
    capture = _open(path)
    try:
        return VideoInfo(
            path=Path(path),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def iter_frames(
    path: Path, start_s: float = 0.0, end_s: float | None = None, stride: int = 1
) -> Iterator[Frame]:
    """Percorre os quadros entre start_s e end_s, devolvendo 1 a cada `stride`."""
    if stride < 1:
        raise ValueError("stride deve ser >= 1")
    capture = _open(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
        first = int(round(start_s * fps))
        last = None if end_s is None else int(round(end_s * fps))
        if first:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        while last is None or index < last:
            ok, image = capture.read()
            if not ok:
                break
            if (index - first) % stride == 0:
                yield Frame(index=index, time_s=index / fps, image=image)
            index += 1
    finally:
        capture.release()


def _open(path: Path) -> cv2.VideoCapture:
    if not Path(path).exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Não foi possível abrir o vídeo: {path}")
    return capture
