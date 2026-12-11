"""Persistência dos artefatos e relatório técnico da Etapa 2."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from medmonitor.alerts.engine import AlertBuildResult
from medmonitor.audio.results import AudioAnalysisResult
from medmonitor.config.settings import AudioConfig
from medmonitor.core.models import AnomalyEvent

_EVENT_COLUMNS = [
    "modality", "kind", "method", "signal", "subject_id", "hadm_id", "stay_id",
    "start", "end", "severity", "score", "description", "evidence",
]
_THRESHOLD_FIELDS = (
    "frame_seconds",
    "silence_rms",
    "low_energy_rms",
    "fatigue_pause_ratio",
    "fatigue_pause_seconds",
    "fatigue_voiced_ratio",
    "fatigue_f0_variability",
    "fatigue_speech_rate",
    "respiratory_pause_rate",
    "respiratory_pause_ratio",
    "respiratory_shimmer_percent",
    "minimum_quality_seconds",
)


def write_audio_outputs(
    output_dir: Path,
    result: AudioAnalysisResult,
    alert_result: AlertBuildResult,
    settings: AudioConfig,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / "transcricao.json"
    events_path = output_dir / "eventos_voz.csv"
    alerts_path = output_dir / "alerts.jsonl"
    summary_path = output_dir / "summary.json"
    features_path = output_dir / "features_acusticas.json"
    report_path = output_dir / "relatorio_etapa2.md"

    transcript = result.transcript
    transcript_payload = {
        "transcribed": transcript is not None,
        "text": transcript.text if transcript else "",
        "language": transcript.language if transcript else settings.language,
        "duration_s": transcript.duration_s if transcript else result.duration_s,
        "provider": transcript.provider if transcript else "não utilizado",
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "confidence": segment.confidence,
            }
            for segment in transcript.segments
        ] if transcript else [],
    }
    transcript_path.write_text(
        json.dumps(transcript_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    records = []
    for event in result.events:
        record = event.to_record()
        record["evidence"] = json.dumps(record["evidence"], ensure_ascii=False)
        records.append(record)
    pd.DataFrame(records, columns=_EVENT_COLUMNS).to_csv(
        events_path, index=False, encoding="utf-8"
    )

    event_counts = Counter(event.kind for event in result.events)
    summary = {
        "audio_file": result.audio_path,
        "duration_s": result.duration_s,
        "speech_provider": result.speech_provider,
        "nlp_provider": result.nlp_provider,
        "audio_sent_to_cloud": result.audio_sent_to_cloud,
        "text_sent_to_cloud": result.text_sent_to_cloud,
        "privacy": result.privacy_message,
        "transcribed": transcript is not None,
        "events_total": len(result.events),
        "events_by_kind": dict(event_counts),
        "alerts_total": len(alert_result.alerts),
        "alerts_below_threshold": alert_result.below_threshold,
        "alerts_suppressed": alert_result.suppressed,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    features_payload = {
        "features": result.features,
        "thresholds": {name: getattr(settings, name) for name in _THRESHOLD_FIELDS},
    }
    features_path.write_text(
        json.dumps(features_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path.write_text(
        _render_report(result, alert_result, settings, summary), encoding="utf-8"
    )
    return {
        "report": report_path,
        "transcript": transcript_path,
        "events": events_path,
        "alerts": alerts_path,
        "summary": summary_path,
        "features": features_path,
    }


def _render_report(
    result: AudioAnalysisResult,
    alert_result: AlertBuildResult,
    settings: AudioConfig,
    summary: dict[str, Any],
) -> str:
    transcript = result.transcript
    segment_rows = []
    if transcript:
        for segment in transcript.segments:
            escaped_text = segment.text.replace("|", "\\|")
            segment_rows.append(
                f"| {segment.start:.2f} | {segment.end:.2f} | {escaped_text} |"
            )
    segments = "\n".join(segment_rows) or "| — | — | Nenhum segmento de fala disponível. |"
    terms = (
        "\n".join(
            f"| {term.matched_text} | {term.start} | {term.end} | {term.severity.name} |"
            for term in result.critical_terms
        )
        or "| — | — | — | — |"
    )
    alerts = (
        "\n".join(
            f"- **{alert.event.severity.label}** — {alert.message} "
            f"(destinatários: {', '.join(alert.recipients)})"
            for alert in alert_result.alerts
        )
        or "_Nenhum alerta atingiu o limiar configurado._"
    )
    sentiment = (
        f"{result.insights.sentiment} — {json.dumps(result.insights.sentiment_scores, ensure_ascii=False)}"
        if result.insights
        else "Não analisado."
    )
    thresholds = ", ".join(
        f"{name}={getattr(settings, name)}" for name in _THRESHOLD_FIELDS
    )
    return f"""# Relatório técnico — Etapa 2: Análise de Áudio

## Arquivo analisado
- **Arquivo:** `{result.audio_path}`
- **Duração:** {result.duration_s:.2f} s
- **Transcrição:** {transcript.provider if transcript else "não realizada"}
- **Análise textual:** {result.nlp_provider}

## Privacidade
{result.privacy_message}.
Áudio enviado à nuvem: **{"sim" if result.audio_sent_to_cloud else "não"}**.
Transcrição enviada à nuvem: **{"sim" if result.text_sent_to_cloud else "não"}**.

## Análise acústica local
As características abaixo são medidas locais e heurísticas; não constituem diagnóstico.

| Característica | Valor |
|---|---:|
{chr(10).join(f"| {name} | {value} |" for name, value in result.features.items())}

**Limiares aplicados:** {thresholds}

## Transcrição
{transcript.text if transcript else "_Transcrição não disponível neste modo/provedor._"}

| Início (s) | Fim (s) | Segmento |
|---:|---:|---|
{segments}

## Termos críticos
| Termo encontrado | Início no texto | Fim no texto | Gravidade sugerida |
|---|---:|---:|---|
{terms}

## Sentimento
{sentiment}

## Alertas
{alerts}

## Resumo
- Eventos: {summary["events_total"]}
- Alertas: {summary["alerts_total"]}
- Eventos abaixo do limiar: {summary["alerts_below_threshold"]}
- Eventos redundantes suprimidos: {summary["alerts_suppressed"]}

> As regras acústicas e o léxico são ferramentas de triagem experimental. A interpretação clínica
> deve ser feita por profissionais de saúde e validada com dados representativos.
"""
