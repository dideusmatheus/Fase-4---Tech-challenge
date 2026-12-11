"""Janela ao vivo (OpenCV) para acompanhar a análise enquanto a pipeline roda."""

from __future__ import annotations

import cv2
import numpy as np

WINDOW = "Etapa 1 - Analise de Video  (q ou ESC fecha a janela; a analise continua)"


class LiveViewer:
    """Mostra quadros numa janela. Se desativado, sem tela ou fechado pelo usuário, não faz nada."""

    def __init__(self, enabled: bool = True, width: int = 960) -> None:
        self.width = width
        self.enabled = enabled
        self.error: str | None = None
        if enabled:
            try:
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            except cv2.error as exc:  # ambiente sem interface gráfica
                self.enabled, self.error = False, str(exc).strip().splitlines()[0]

    def show(self, image: np.ndarray) -> None:
        if not self.enabled:
            return
        height = int(image.shape[0] * self.width / image.shape[1])
        try:
            cv2.imshow(WINDOW, cv2.resize(image, (self.width, height), interpolation=cv2.INTER_AREA))
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            self.close()
            return
        if key in (ord("q"), 27):
            self.close()

    def close(self) -> None:
        if self.enabled:
            self.enabled = False
            try:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
            except cv2.error:
                pass
