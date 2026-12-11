"""Detecção de pessoas e objetos de cena com YOLOv8 (pesos COCO pré-treinados)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medmonitor.video.reader import Frame

# Objetos COCO que podem aparecer em um quarto/sala de reabilitação.
SCENE_OBJECTS = frozenset({"bed", "couch", "chair", "bench", "dining table", "tv", "bottle", "cup"})


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 em pixels


@dataclass(frozen=True)
class SceneSample:
    time_s: float
    detections: tuple[Detection, ...]

    @property
    def persons(self) -> list[Detection]:
        return [d for d in self.detections if d.label == "person"]

    @property
    def person_count(self) -> int:
        return len(self.persons)


@dataclass(frozen=True)
class Absence:
    """Intervalo em que nenhuma pessoa foi vista em cena."""

    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class ObjectDetector:
    """YOLOv8 em CPU. O modelo `n` (nano) é suficiente para pessoas e móveis."""

    def __init__(self, model_path: Path, confidence: float = 0.4):
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        model_path = Path(attempt_download_asset(Path(model_path)))  # baixa se faltar
        self._model = YOLO(str(model_path))
        self._confidence = confidence

    def detect(self, frame: Frame) -> SceneSample:
        result = self._model.predict(frame.image, conf=self._confidence, verbose=False)[0]
        names = result.names
        detections = tuple(
            Detection(
                label=names[int(cls)],
                confidence=float(conf),
                box=tuple(float(v) for v in xyxy),
            )
            for xyxy, conf, cls in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
                strict=True,
            )
        )
        return SceneSample(frame.time_s, detections)

    def detect_all(self, frames: Iterable[Frame]) -> list[SceneSample]:
        return [self.detect(frame) for frame in frames]


def find_absences(samples: list[SceneSample], min_seconds: float) -> list[Absence]:
    """Intervalos sem nenhuma pessoa em cena que duram pelo menos `min_seconds`."""
    absences: list[Absence] = []
    start: float | None = None
    last_time = 0.0
    for sample in samples:
        if sample.person_count == 0:
            start = sample.time_s if start is None else start
        elif start is not None:
            absences.append(Absence(start, sample.time_s))
            start = None
        last_time = sample.time_s
    if start is not None:
        absences.append(Absence(start, last_time))
    return [a for a in absences if a.duration_s >= min_seconds]


def summarize_scene(samples: list[SceneSample]) -> dict:
    """Resumo da cena: pessoas por amostra e objetos mais vistos (nº de amostras em que apareceram)."""
    counts = Counter()
    for sample in samples:
        counts.update({d.label for d in sample.detections if d.label in SCENE_OBJECTS})
    persons = [s.person_count for s in samples]
    return {
        "amostras": len(samples),
        "amostras_com_pessoa": int(np.sum(np.array(persons) > 0)) if persons else 0,
        "max_pessoas": max(persons, default=0),
        "objetos": dict(counts.most_common()),
    }
