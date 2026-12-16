"""Artefatos da Etapa 1: gráfico dos ângulos, summary.json, deviations.csv e relatorio_etapa1.md."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # sem janela: gera apenas arquivos
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from medmonitor.alerts.engine import AlertBuildResult  # noqa: E402
from medmonitor.config.settings import VideoConfig  # noqa: E402
from medmonitor.core.models import AnomalyEvent, Severity  # noqa: E402
from medmonitor.video.deviations import Deviation  # noqa: E402
from medmonitor.video.pose import JOINT_NAMES  # noqa: E402
from medmonitor.video.reader import VideoInfo  # noqa: E402
from medmonitor.video.results import ExerciseResult  # noqa: E402

SOURCE = (
    'Tone and Tighten, "BEST Knee Strengthening Exercises for Beginners" (YouTube, id rsSV_lqbEVo, 2026). '
    "Licença padrão do YouTube: uso acadêmico com citação, sem redistribuição do vídeo."
)
_SEVERITY_COLOR = {
    Severity.LOW: "#9ecae1", Severity.MEDIUM: "#fdd835", Severity.HIGH: "#fb8c00", Severity.CRITICAL: "#e53935",
}

LIMITATIONS = [
    "Uma perna é analisada por vez (vista de lado): a simetria entre pernas não é calculada.",
    "O vídeo é editado: repetições cortadas por mudança de câmera são descartadas da contagem.",
    "O ângulo é medido em 2D (plano da imagem); rotações da perna fora do plano subestimam a flexão.",
    "YOLOv8 usa classes COCO: detecta pessoas e móveis, mas não instrumentos cirúrgicos nem a "
    "'área crítica' de um centro cirúrgico; aqui ele confirma a presença do paciente em cena.",
    "O vídeo é uma demonstração correta feita por modelo saudável: poucos desvios reais são esperados; "
    "os limiares foram calibrados nele e não em pacientes.",
    "O paciente da demonstração (id simulado) e o horário da sessão são declarados, não vêm do vídeo.",
]


def deviations_frame(deviations: list[Deviation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "exercicio": d.exercise, "tipo": d.kind, "severidade": d.severity.name,
                "inicio_s": round(d.start_s, 1), "fim_s": round(d.end_s, 1), "score": round(d.score, 2),
                "descricao": d.description,
            }
            for d in deviations
        ]
    )


def plot_angles(results: list[ExerciseResult], output_path: Path) -> Path:
    fig, axes = plt.subplots(len(results), 1, figsize=(11, 3.2 * len(results)), squeeze=False)
    for ax, result in zip(axes[:, 0], results, strict=True):
        s, spec = result.series, result.spec
        ax.plot(s.times_s, s.angle_deg, color="#1f77b4", lw=1.6, label=f"ângulo do {JOINT_NAMES[spec.joint]}")
        if spec.extension_target_deg:
            ax.axhline(spec.extension_target_deg, color="#2e7d32", ls="--", lw=1, label="extensão alvo")
        if spec.flexion_target_deg:
            ax.axhline(spec.flexion_target_deg, color="#6a1b9a", ls="--", lw=1, label="flexão alvo")
        for rep in result.repetitions:
            if spec.count_joint:  # contagem em outra articulação: só marca o instante
                ax.axvline(rep.bottom_s, color="#6a1b9a", lw=0.8, alpha=0.5)
            else:
                peak = rep.extension_deg if spec.rep_at == "extension" else rep.flexion_deg
                ax.plot(rep.bottom_s, peak, "o", color="#6a1b9a", ms=5)
        for dev in result.deviations:
            ax.axvspan(dev.start_s, dev.end_s, color=_SEVERITY_COLOR[dev.severity], alpha=0.35)
        ax.set_title(f"Exercício {spec.key} - {spec.label} (lado {result.side}, {len(result.repetitions)} repetições)", fontsize=10)
        ax.set_ylabel("graus")
        ax.set_ylim(0, 200)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    axes[-1, 0].set_xlabel("tempo no vídeo (s)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path


def build_summary(
    results: list[ExerciseResult], scene: dict, info: VideoInfo, config: VideoConfig,
    events: list[AnomalyEvent], alert_result: AlertBuildResult, processing_s: float,
) -> dict[str, Any]:
    exercises = []
    for r in results:
        amplitudes = [rep.amplitude_deg for rep in r.repetitions]
        exercises.append({
            "exercicio": r.spec.key, "descricao": r.spec.label, "tipo": r.spec.kind,
            "trecho_s": [r.spec.start_s, r.spec.end_s], "perna": r.side,
            "articulacao": JOINT_NAMES[r.spec.joint],
            "quadros_analisados": len(r.poses), "fracao_angulo_valido": round(r.series.valid_fraction, 3),
            "repeticoes": len(r.repetitions),
            "amplitude_media_deg": round(float(np.mean(amplitudes)), 1) if amplitudes else None,
            "flexao_minima_deg": round(float(np.nanmin(r.series.angle_deg)), 1),
            "extensao_maxima_deg": round(float(np.nanmax(r.series.angle_deg)), 1),
            "pausas": len(r.pauses), "desvios": len(r.deviations),
        })
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video": {"arquivo": info.path.name, "resolucao": f"{info.width}x{info.height}", "fps": info.fps,
                  "duracao_s": round(info.duration_s, 1), "fonte": SOURCE},
        "paciente_simulado": config.patient_id,
        "inicio_simulado_da_sessao": config.recording_start.isoformat(),
        "tempo_de_processamento_s": round(processing_s, 1),
        "exercicios": exercises,
        "cena": scene,
        "eventos": len(events),
        "alertas": len(alert_result.alerts),
        "alertas_por_severidade": dict(Counter(a.event.severity.name for a in alert_result.alerts)),
        "abaixo_do_limiar": alert_result.below_threshold,
        "suprimidos": alert_result.suppressed,
    }


def write_video_outputs(
    output_dir: Path, results: list[ExerciseResult], deviations: list[Deviation], summary: dict[str, Any],
    alert_result: AlertBuildResult, plot_path: Path | None, annotated_path: Path | None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "desvios.csv"
    deviations_frame(deviations).to_csv(csv_path, index=False, encoding="utf-8")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = output_dir / "relatorio_etapa1.md"
    report_path.write_text(_render(summary, results, alert_result, plot_path, annotated_path), encoding="utf-8")
    return {"desvios": csv_path, "summary": summary_path, "report": report_path}


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _render(summary, results, alert_result, plot_path, annotated_path) -> str:
    video = summary["video"]
    out = [
        "# Relatório - Etapa 1: Análise de Vídeo",
        f"\n_Gerado em {summary['generated_at']}_\n",
        "## 1. Vídeo analisado\n",
        f"- Arquivo: `{video['arquivo']}` ({video['resolucao']}, {video['fps']:.0f} fps, {video['duracao_s']} s)",
        f"- Fonte: {video['fonte']}",
        f"- Paciente (simulado): {summary['paciente_simulado']} | início simulado da sessão: "
        f"{summary['inicio_simulado_da_sessao']}",
        f"- Processamento: {summary['tempo_de_processamento_s']} s em CPU\n",
        "## 2. Método\n",
        "1. **MediaPipe Pose Landmarker** extrai 33 pontos do corpo por quadro (1 a cada 2).",
        "2. O **ângulo do joelho** (quadril-joelho-tornozelo) ou **do quadril** (ombro-quadril-joelho), conforme o "
        "exercício (180° = estendido), é suavizado por mediana móvel e derivado para a velocidade angular.",
        "3. Picos e vales do ângulo definem as **repetições**; trechos parados definem as **pausas**.",
        "4. **Regras** comparam com o padrão esperado de cada exercício e geram desvios: flexão ou extensão "
        "fora do alvo, movimento brusco, pausa longa, fadiga, perda de extensão (estático) e paciente fora de cena.",
        "5. **YOLOv8n** confirma a presença do paciente (e de objetos) 1 vez por segundo.",
        "6. Os desvios viram `AnomalyEvent` (modalidade `video`) e passam pelo mesmo motor de alertas da Etapa 3.\n",
        "## 3. Resultado por exercício\n",
        _table(
            ["Ex.", "Tipo", "Lado", "Articulação", "Repetições", "Amplitude média", "Ângulo mín.", "Ângulo máx.", "Pausas", "Desvios"],
            [[e["exercicio"], e["tipo"], e["perna"], e["articulacao"], e["repeticoes"],
              f"{e['amplitude_media_deg']}°" if e["amplitude_media_deg"] is not None else "-",
              f"{e['flexao_minima_deg']}°", f"{e['extensao_maxima_deg']}°", e["pausas"], e["desvios"]]
             for e in summary["exercicios"]],
        ),
    ]
    for r in results:
        if r.repetitions:
            out += [f"\n**Exercício {r.spec.key} - repetições**\n", _table(
                ["#", "Início (s)", "Flexão", "Extensão", "Amplitude", "Vel. máx."],
                [[x.number, f"{x.start_s:.1f}", f"{x.flexion_deg:.0f}°", f"{x.extension_deg:.0f}°",
                  f"{x.amplitude_deg:.0f}°", f"{x.peak_velocity_deg_s:.0f}°/s"] for x in r.repetitions])]
    if plot_path:
        out += ["\n## 4. Ângulos ao longo do tempo\n", f"![ângulos]({plot_path.name})\n",
                "_Faixas coloridas = desvios; pontos ou linhas roxas = cada repetição contada._"]
    deviations = sorted((d for r in results for d in r.deviations), key=lambda d: d.start_s)
    out += ["\n## 5. Desvios detectados\n"]
    out += [_table(["Ex.", "Tempo (s)", "Severidade", "Descrição"],
                   [[d.exercise, f"{d.start_s:.0f}-{d.end_s:.0f}", d.severity.label, d.description]
                    for d in deviations])] if deviations else ["Nenhum desvio nos exercícios."]
    out += ["\n## 6. Alertas para a equipe\n",
            f"{len(alert_result.alerts)} alerta(s); {alert_result.below_threshold} desvio(s) de baixa "
            f"severidade ficaram como observação e {alert_result.suppressed} redundante(s) foram agrupados.\n"]
    out += [f"- `{a.alert_id}` **{a.event.severity.label}** -> {', '.join(a.recipients)}: {a.event.description}"
            for a in alert_result.alerts]
    scene = summary["cena"]
    out += ["\n## 7. Cena (YOLOv8)\n",
            f"- Pessoa presente em {scene['amostras_com_pessoa']} de {scene['amostras']} amostras "
            f"(máx. {scene['max_pessoas']} pessoa(s)).",
            f"- Objetos de cena vistos (amostras): {scene['objetos'] or 'nenhum'}.",
            "\n## 8. Limitações\n"] + [f"- {item}" for item in LIMITATIONS]
    if annotated_path:
        out += ["\n## 9. Arquivos\n", f"- Vídeo anotado: `{annotated_path.name}` (não versionado)."]
    return "\n".join(out) + "\n"
