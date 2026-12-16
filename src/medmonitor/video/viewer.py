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
        self._opened = False  # a janela só é criada no primeiro quadro, para nunca ficar vazia

    def show(self, image: np.ndarray) -> None:
        if not self.enabled:
            return
        height = int(image.shape[0] * self.width / image.shape[1])
        try:
            cv2.imshow(WINDOW, cv2.resize(image, (self.width, height), interpolation=cv2.INTER_AREA))
            self._opened = True
            key = cv2.waitKey(1) & 0xFF
        except cv2.error as exc:  # ambiente sem interface gráfica
            print(f"   ⚠️  Sem janela de vídeo neste ambiente ({str(exc).strip().splitlines()[0]}); seguindo sem exibir.")
            self.close()
            return
        if key in (ord("q"), 27):
            self.close()

    def close(self) -> None:
        self.enabled = False
        if self._opened:
            self._opened = False
            try:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
            except cv2.error:
                pass
