"""Gera o vídeo anotado: articulação, ângulo, contador de repetições e desvios."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from medmonitor.config.settings import ExerciseSpec
from medmonitor.video.angles import joint_angle
from medmonitor.video.objects import SceneSample
from medmonitor.video.pose import JOINT_NAMES, JOINTS, PoseFrame
from medmonitor.video.reader import iter_frames, read_info
from medmonitor.video.results import ExerciseResult

GREEN, RED, WHITE, DARK = (80, 200, 80), (60, 60, 230), (255, 255, 255), (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ascii(text: str) -> str:
    """As fontes do OpenCV não têm acentos nem o símbolo de grau."""
    text = text.replace("°", " graus")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def write_annotated_video(
    video_path: Path, output_path: Path, results: list[ExerciseResult], stride: int,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> int:
    """Escreve só os trechos analisados, na taxa efetiva da análise. Devolve nº de quadros.

    `on_frame` recebe cada quadro anotado (usado para exibir ao vivo).
    """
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
                annotated = _draw(frame.image, frame.time_s, result, pose)
                writer.write(annotated)
                if on_frame:
                    on_frame(annotated)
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
        _draw_joint(canvas, pose.landmarks, JOINTS[result.spec.joint][result.side], angle, color)

    done = sum(1 for r in result.repetitions if r.bottom_s <= time_s)
    _banner(canvas, f"Exercicio {result.spec.key} | {_ascii(result.spec.label)}", 0, DARK)
    if result.spec.kind == "dynamic" or result.spec.count_joint:
        _counter(canvas, done)
    if active:
        worst = max(active, key=lambda d: d.severity)
        _banner(canvas, f"{worst.severity.label}: {_ascii(worst.description)}", canvas.shape[0] - 48, RED)
    return canvas


def _counter(canvas: np.ndarray, count: int) -> None:
    """Caixa grande com o número de repetições, no canto superior direito."""
    right = canvas.shape[1] - 16
    cv2.rectangle(canvas, (right - 230, 64), (right, 214), DARK, -1)
    cv2.rectangle(canvas, (right - 230, 64), (right, 214), GREEN, 4)
    cv2.putText(canvas, "REPETICOES", (right - 208, 98), FONT, 0.9, WHITE, 2, cv2.LINE_AA)
    text = str(count)
    (width, _), _ = cv2.getTextSize(text, FONT, 3.0, 6)
    cv2.putText(canvas, text, (right - 115 - width // 2, 190), FONT, 3.0, GREEN, 6, cv2.LINE_AA)


def _draw_joint(canvas: np.ndarray, landmarks: np.ndarray, joints, angle: float | None, color) -> None:
    points = [tuple(int(v) for v in landmarks[j, :2]) for j in joints]
    cv2.polylines(canvas, [np.array(points)], False, color, 6, cv2.LINE_AA)
    for point in points:
        cv2.circle(canvas, point, 10, WHITE, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, 10, color, 3, cv2.LINE_AA)
    if angle is not None:
        origin = (points[1][0] + 18, points[1][1] - 18)
        cv2.putText(canvas, f"{angle:.0f} graus", origin, FONT, 1.1, DARK, 6, cv2.LINE_AA)
        cv2.putText(canvas, f"{angle:.0f} graus", origin, FONT, 1.1, WHITE, 2, cv2.LINE_AA)


def draw_live(
    image: np.ndarray, pose: PoseFrame, spec: ExerciseSpec, min_visibility: float, count: int | None = None
) -> np.ndarray:
    """Quadro ao vivo da etapa de pose: articulação, ângulo bruto e contador parcial."""
    canvas = image.copy()
    status = "pessoa nao detectada"
    if pose.landmarks is not None:
        sides = JOINTS[spec.joint]
        side = spec.side or max(sides, key=lambda name: pose.landmarks[list(sides[name]), 2].mean())
        joints = list(sides[side])
        if np.all(pose.landmarks[joints, 2] >= min_visibility):
            angle = joint_angle(*(pose.landmarks[j, :2] for j in joints))
            _draw_joint(canvas, pose.landmarks, joints, angle, GREEN)
            status = f"{JOINT_NAMES[spec.joint]} {side}: {angle:.0f} graus"
        else:
            status = "perna fora de vista"
    _banner(canvas, f"Exercicio {spec.key} | {_ascii(spec.label)}", 0, DARK)
    _banner(canvas, f"POSE ao vivo | {pose.time_s:6.1f} s | {status}", canvas.shape[0] - 48, DARK)
    if count is not None:
        _counter(canvas, count)
    return canvas


def draw_detections(image: np.ndarray, sample: SceneSample, time_s: float) -> np.ndarray:
    """Quadro ao vivo da etapa YOLO: caixas de pessoas (verde) e objetos (amarelo)."""
    canvas = image.copy()
    for det in sample.detections:
        x1, y1, x2, y2 = (int(v) for v in det.box)
        color = GREEN if det.label == "person" else (0, 200, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(canvas, f"{det.label} {det.confidence:.0%}", (x1 + 6, max(y1 - 8, 24)), FONT, 0.8, color, 2, cv2.LINE_AA)
    _banner(canvas, f"YOLOv8 ao vivo | {time_s:6.1f} s | pessoas em cena: {sample.person_count}", 0, DARK)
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
