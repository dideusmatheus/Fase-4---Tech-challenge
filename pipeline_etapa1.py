"""Pipeline da Etapa 1 - Análise de Vídeo.

Executa tudo de ponta a ponta (pose com MediaPipe, objetos com YOLOv8, ângulos,
repetições, desvios, alertas, vídeo anotado e relatório):

    .venv\\Scripts\\python.exe pipeline_etapa1.py

Opções úteis:
    --no-show            não abre a janela com o vídeo ao vivo (padrão: abre)
    --no-video           pula a geração do vídeo anotado (mais rápido)
    --replay-delay 0.5   simula tempo real: 0,5 s entre alertas
    --video ARQUIVO      analisa outro arquivo da pasta data/videos
    --output-dir DIR     muda a pasta de saída (padrão: outputs/etapa1)
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

# Silencia os logs nativos do MediaPipe/TensorFlow Lite (devem ser definidos antes do import).
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from medmonitor.config.settings import PathsConfig, Settings  # noqa: E402
from medmonitor.pipelines.video_pipeline import VideoAnalysisPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Etapa 1 - Análise de Vídeo")
    parser.add_argument("--data-dir", type=Path, help="pasta de dados (padrão: ./data)")
    parser.add_argument("--output-dir", type=Path, help="pasta de saída (padrão: ./outputs/etapa1)")
    parser.add_argument("--video", help="nome do arquivo em data/videos (padrão: exercicio2.mp4)")
    parser.add_argument("--no-show", action="store_true", help="não abrir a janela com o vídeo ao vivo")
    parser.add_argument("--no-video", action="store_true", help="não gerar o vídeo anotado")
    parser.add_argument("--replay-delay", type=float, default=0.0, help="segundos entre alertas")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # emojis e acentos no terminal do Windows

    settings = Settings()
    paths = {"data_dir": args.data_dir, "video_output_dir": args.output_dir}
    paths = {k: v for k, v in paths.items() if v}
    if paths:
        settings = dataclasses.replace(settings, paths=dataclasses.replace(PathsConfig(), **paths))
    if args.video:
        settings = dataclasses.replace(settings, video=dataclasses.replace(settings.video, video_name=args.video))

    VideoAnalysisPipeline(
        settings, annotate=not args.no_video, replay_delay=args.replay_delay, show=not args.no_show
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
