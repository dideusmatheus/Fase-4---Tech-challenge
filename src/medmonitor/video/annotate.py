"""Gera o vídeo anotado: perna, ângulo do joelho, repetição atual e desvios."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import cv2
import numpy as np

from medmonitor.video.pose import LEG_JOINTS
from medmonitor.video.reader import iter_frames, read_info
from medmonitor.video.results import ExerciseResult

GREEN, RED, WHITE, DARK = (80, 200, 80), (60, 60, 230), (255, 255, 255), (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ascii(text: str) -> str:
    """As fontes do OpenCV não têm acentos nem o símbolo de grau."""
    text = text.replace("°", " graus")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def write_annotated_video(video_path: Path, output_path: Path, results: list[ExerciseResult], stride: int) -> int:
    """Escreve só os trechos analisados, na taxa efetiva da análise. Devolve nº de quadros."""
    info = read_info(video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps / stride, (info.width, info.height)
    )
    written = 0
    try:
        for result in results:
            poses = {p.index: p for p in result.poses}
            for frame in iter_frames(video_path, result.spec.start_s, result.spec.end_s, stride):
                pose = poses.get(frame.index)
                writer.write(_draw(frame.image, frame.time_s, result, pose))
                written += 1
    finally:
        writer.release()
    return written


def _draw(image: np.ndarray, time_s: float, result: ExerciseResult, pose) -> np.ndarray:
    canvas = image.copy()
    active = [d for d in result.deviations if d.start_s <= time_s <= d.end_s]
    color = RED if active else GREEN

    angle = _angle_at(result, time_s)
    if pose is not None and pose.landmarks is not None:
        hip, knee, ankle = (pose.landmarks[j, :2] for j in LEG_JOINTS[result.side])
        points = [tuple(int(v) for v in p) for p in (hip, knee, ankle)]
        cv2.polylines(canvas, [np.array(points)], False, color, 6, cv2.LINE_AA)
        for point in points:
            cv2.circle(canvas, point, 10, WHITE, -1, cv2.LINE_AA)
            cv2.circle(canvas, point, 10, color, 3, cv2.LINE_AA)
        if angle is not None:
            cv2.putText(canvas, f"{angle:.0f} graus", (points[1][0] + 18, points[1][1] - 18),
                        FONT, 1.1, DARK, 6, cv2.LINE_AA)
            cv2.putText(canvas, f"{angle:.0f} graus", (points[1][0] + 18, points[1][1] - 18),
                        FONT, 1.1, WHITE, 2, cv2.LINE_AA)

    done = sum(1 for r in result.repetitions if r.bottom_s <= time_s)
    header = f"Exercicio {result.spec.key} | {_ascii(result.spec.label)}"
    if result.spec.kind == "dynamic":
        header += f" | repeticao {done}/{len(result.repetitions)}"
    _banner(canvas, header, 0, DARK)
    if active:
        worst = max(active, key=lambda d: d.severity)
        _banner(canvas, f"{worst.severity.label}: {_ascii(worst.description)}", canvas.shape[0] - 48, RED)
    return canvas


def _angle_at(result: ExerciseResult, time_s: float) -> float | None:
    series = result.series
    if not len(series):
        return None
    nearest = int(np.argmin(np.abs(series.times_s - time_s)))
    value = series.angle_deg[nearest]
    return None if np.isnan(value) else float(value)


def _banner(canvas: np.ndarray, text: str, top: int, color) -> None:
    cv2.rectangle(canvas, (0, top), (canvas.shape[1], top + 48), color, -1)
    cv2.putText(canvas, text, (16, top + 33), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
