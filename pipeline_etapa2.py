"""Pipeline da Etapa 2 - Análise de Áudio.

Exemplo local:
    .venv\\Scripts\\python.exe pipeline_etapa2.py --audio consulta.wav --no-cloud

Exemplo AWS:
    .venv\\Scripts\\python.exe pipeline_etapa2.py --audio consulta.wav
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from medmonitor.config.settings import AudioConfig, PathsConfig, Settings  # noqa: E402
from medmonitor.pipelines.audio_pipeline import AudioAnalysisPipeline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Etapa 2 - Análise de Áudio")
    parser.add_argument("--audio", required=True, help="arquivo de áudio ou nome em data/audio")
    parser.add_argument(
        "--provider-speech", choices=("aws", "azure", "whisper"), help="provedor de transcrição"
    )
    parser.add_argument(
        "--provider-nlp", choices=("aws", "azure", "local"), help="provedor de análise textual"
    )
    parser.add_argument("--no-cloud", action="store_true", help="força processamento sem nuvem")
    parser.add_argument("--language", help="idioma do áudio (padrão: pt-BR)")
    parser.add_argument("--output-dir", type=Path, help="pasta de saída (padrão: outputs/etapa2)")
    parser.add_argument("--data-dir", type=Path, help="pasta de dados (padrão: ./data)")
    parser.add_argument("--replay-delay", type=float, default=0.0, help="segundos entre alertas")
    args = parser.parse_args(argv)
    if args.no_cloud and args.provider_speech in {"aws", "azure"}:
        parser.error("--no-cloud não pode ser usado com transcrição remota; escolha whisper.")
    if args.no_cloud and args.provider_nlp in {"aws", "azure"}:
        parser.error("--no-cloud força o provedor NLP local.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(override=False)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = Settings()
    paths = {}
    if args.data_dir:
        paths["data_dir"] = args.data_dir
    if args.output_dir:
        paths["audio_output_dir"] = args.output_dir
    if paths:
        settings = dataclasses.replace(
            settings, paths=dataclasses.replace(PathsConfig(), **paths)
        )

    audio = AudioConfig.from_env()
    if args.provider_speech:
        audio = dataclasses.replace(audio, speech_provider=args.provider_speech)
    if args.provider_nlp:
        audio = dataclasses.replace(audio, nlp_provider=args.provider_nlp)
    if args.language:
        audio = dataclasses.replace(audio, language=args.language)
    if args.no_cloud:
        audio = dataclasses.replace(audio, cloud_enabled=False, nlp_provider="local")
    settings = dataclasses.replace(settings, audio=audio)

    audio_path = Path(args.audio)
    if not audio_path.is_absolute() and not audio_path.exists():
        candidate = settings.paths.audio_dir / audio_path
        if candidate.exists():
            audio_path = candidate
    AudioAnalysisPipeline(settings, replay_delay=args.replay_delay).run(audio_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
