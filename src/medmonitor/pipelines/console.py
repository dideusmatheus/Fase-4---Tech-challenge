"""Formatação de terminal compartilhada pelas pipelines (print + emojis, etapas numeradas)."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from medmonitor.config.settings import PROJECT_ROOT

WIDTH = 78
COLUMN = 54  # largura da coluna de rótulos nas linhas "rótulo ... valor"


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def row(label: str, value: str, width: int = COLUMN) -> None:
    print(f"   {label:<{width}}{value}")


@contextmanager
def quiet_native_stderr() -> Iterator[None]:
    """Descarta o stderr do processo (nível do sistema) enquanto bibliotecas nativas imprimem logs.

    MediaPipe/LiteRT escrevem direto no descritor 2, sem passar pelo `sys.stderr`; variáveis de
    ambiente não os silenciam. Erros do Python são mostrados normalmente ao sair do bloco.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def banner(title: str, subtitle: str = "") -> None:
    print("=" * WIDTH)
    print(f" {title}")
    if subtitle:
        print(f"    {subtitle}")
    print("=" * WIDTH)


class StageTracker:
    """Imprime o cabeçalho numerado de cada etapa e o tempo que ela levou."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.number = 0

    @contextmanager
    def stage(self, icon: str, title: str, description: str = "") -> Iterator[None]:
        self.number += 1
        print()
        print("-" * WIDTH)
        print(f"{icon} [{self.number}/{self.total}] {title}")
        if description:
            print(f"      {description}")
        started = time.perf_counter()
        yield
        print(f"   ⏱️  concluído em {time.perf_counter() - started:.1f}s")
