"""Artefatos de saída: anomalies.csv, summary.json e relatorio_etapa1.md."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from medmonitor.alerts.engine import AlertBuildResult
from medmonitor.core.models import AnomalyEvent, Modality, Severity

_MODALITY_LABEL = {
    Modality.VITALS: "Sinais vitais",
    Modality.PRESCRIPTION: "Prescrições",
    Modality.MOVEMENT: "Movimentação",
}

_METHOD_DESCRIPTION = {
    "clinical_range": "Faixas clínicas (regras) - limiares de alerta/crítico por sinal, com persistência.",
    "robust_zscore": "Z-score robusto (mediana/MAD) em janela deslizante da linha de base do paciente.",
    "isolation_forest": "Isolation Forest multivariado sobre (FC, PAS, PAD, SpO2, FR) por hora.",
    "dose_ratio": "Razão entre doses consecutivas do mesmo medicamento na internação.",
    "robust_zscore_log_dose": "Z-score robusto do log da dose vs. todas as ordens do medicamento.",
    "robust_zscore_daily_count": "Z-score robusto da contagem diária de medicamentos novos.",
    "reposition_gap": "Intervalo entre reposicionamentos registrados (risco de lesão por pressão).",
    "jh_hlm_drop": "Queda na escala de mobilidade JH-HLM entre registros consecutivos.",
    "activity_density": "Densidade de registros de posição/atividade em janela curta.",
}


def events_to_frame(events: list[AnomalyEvent]) -> pd.DataFrame:
    records = [e.to_record() | {"evidence": json.dumps(e.evidence, ensure_ascii=False)} for e in events]
    return pd.DataFrame(records)


def build_summary(
    events: list[AnomalyEvent], result: AlertBuildResult, data_stats: dict[str, Any]
) -> dict[str, Any]:
    alerts = result.alerts
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data": data_stats,
        "events_total": len(events),
        "events_by_modality": dict(Counter(e.modality.value for e in events)),
        "events_by_method": dict(Counter(e.method for e in events)),
        "events_by_severity": dict(Counter(e.severity.name for e in events)),
        "alerts_total": len(alerts),
        "alerts_by_severity": dict(Counter(a.event.severity.name for a in alerts)),
        "alerts_by_modality": dict(Counter(a.event.modality.value for a in alerts)),
        "below_alert_threshold": result.below_threshold,
        "suppressed_redundant": result.suppressed,
    }


def write_outputs(
    output_dir: Path,
    events: list[AnomalyEvent],
    result: AlertBuildResult,
    data_stats: dict[str, Any],
    plot_files: list[Path],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(events, result, data_stats)

    csv_path = output_dir / "anomalies.csv"
    events_to_frame(events).to_csv(csv_path, index=False, encoding="utf-8")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = output_dir / "relatorio_etapa1.md"
    report_path.write_text(_render_markdown(summary, result, plot_files), encoding="utf-8")
    return {"anomalies": csv_path, "summary": summary_path, "report": report_path}


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _render_markdown(
    summary: dict[str, Any], result: AlertBuildResult, plot_files: list[Path]
) -> str:
    severity_order = sorted(Severity, reverse=True)

    by_modality = [
        [_MODALITY_LABEL.get(Modality(k), k), v, summary["alerts_by_modality"].get(k, 0)]
        for k, v in summary["events_by_modality"].items()
    ]
    by_method = [
        [m, _METHOD_DESCRIPTION.get(m, ""), n] for m, n in summary["events_by_method"].items()
    ]
    by_severity = [
        [s.label, summary["events_by_severity"].get(s.name, 0),
         summary["alerts_by_severity"].get(s.name, 0)]
        for s in severity_order
    ]

    top = sorted(result.alerts, key=lambda a: (-a.event.severity, -a.event.score))[:15]
    examples = [
        [a.alert_id, a.event.severity.label, a.event.modality.value, a.message.split("| ", 2)[-1]]
        for a in top
    ]

    data = summary["data"]
    plots = "\n".join(f"![{p.stem}](plots/{p.name})" for p in plot_files) or "_(sem gráficos)_"

    return f"""# Relatório técnico - Etapa 1: Detecção de Anomalias

Gerado em {summary['generated_at']} a partir do MIMIC-IV Clinical Database Demo 2.2.

## 1. Dados processados
{_table(["Fonte", "Registros úteis", "Observações"], [
    ["Sinais vitais (chartevents)", data["vitals"]["records"],
     f"{data['vitals']['dropped_implausible']} leituras implausíveis descartadas; {data['vitals']['stays']} internações UTI"],
    ["Prescrições", data["prescriptions"]["records"],
     f"{data['prescriptions']['non_numeric_dose']} sem dose numérica; {data['prescriptions']['invalid_interval']} com fim < início"],
    ["Movimentação (registros de enfermagem)", data["movement"]["records"],
     f"{data['movement']['reposition']} reposicionamentos, {data['movement']['mobility']} níveis de mobilidade"],
])}

## 2. Técnicas aplicadas
{_table(["Método", "Descrição", "Eventos"], by_method)}

## 3. Resultados
- **{summary['events_total']} eventos** detectados -> **{summary['alerts_total']} alertas** para a equipe
  ({summary['below_alert_threshold']} eventos de baixa severidade ficaram como observação e
  {summary['suppressed_redundant']} eventos redundantes foram absorvidos por alertas mais graves).

{_table(["Modalidade", "Eventos", "Alertas"], by_modality)}

{_table(["Severidade", "Eventos", "Alertas"], by_severity)}

## 4. Exemplos de anomalias detectadas (maior severidade)
{_table(["Alerta", "Severidade", "Modalidade", "Descrição"], examples)}

## 5. Gráficos
{plots}

## 6. Limitações
- O demo tem 100 pacientes e os sinais vitais são horários, não ondas contínuas.
- Os limiares clínicos são genéricos de adultos de UTI e não substituem protocolos institucionais.
- Movimentação vem de registros de enfermagem (proxy); a etapa 2 trará a medição por vídeo.
- Reposicionamento ausente significa *ausência de registro*, não prova de imobilidade: o
  paciente pode ter sido movido sem documentação. Por isso o alerta pede verificação.
- Leituras isoladas e fisiologicamente suspeitas (ex.: SpO2 98 -> 50 -> 100 em 2 h) podem ser
  artefato de sensor; o detector as trata como "confirmar" (severidade ALTA, nunca CRÍTICA).
- Ordens PCA/infusão/epidural ficam fora dos detectores de dose: o campo de dose traz o
  conteúdo da bolsa, não a dose administrada. Doses em faixa ("2-4 mg") também são ignoradas.
- Medicamentos como a insulina têm dose variável por desenho (escala de correção); por isso
  só saltos grandes viram alerta.
- Sem rótulos de anomalia no dataset, não há métrica supervisionada (precisão/recall); a
  avaliação é qualitativa, revisando os exemplos acima.
"""
