"""Pipeline da Etapa 3 - Detecção de Anomalias.

Executa tudo de ponta a ponta (download do dataset, pré-processamento, detecção em
sinais vitais / prescrições / movimentação, alertas e relatório):

    .venv\\Scripts\\python.exe pipeline_etapa3.py

Opções úteis:
    --replay-delay 0.5   simula tempo real: 0,5 s entre alertas
    --no-plots           pula a geração de gráficos
    --output-dir DIR     muda a pasta de saída (padrão: outputs/etapa3)
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from medmonitor.config.settings import PathsConfig, Settings  # noqa: E402
from medmonitor.pipelines.anomaly_pipeline import AnomalyDetectionPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Etapa 3 - Detecção de Anomalias")
    parser.add_argument("--data-dir", type=Path, help="pasta de dados (padrão: ./data)")
    parser.add_argument("--output-dir", type=Path, help="pasta de saída (padrão: ./outputs/etapa3)")
    parser.add_argument("--replay-delay", type=float, default=0.0, help="segundos entre alertas")
    parser.add_argument("--no-plots", action="store_true", help="não gerar gráficos")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # emojis e acentos no terminal do Windows

    settings = Settings()
    overrides = {
        k: v for k, v in {"data_dir": args.data_dir, "output_dir": args.output_dir}.items() if v
    }
    if overrides:
        settings = dataclasses.replace(
            settings, paths=dataclasses.replace(PathsConfig(), **overrides)
        )

    AnomalyDetectionPipeline(
        settings, replay_delay=args.replay_delay, make_plots=not args.no_plots
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
