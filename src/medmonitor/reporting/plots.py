"""Gráficos de linha do tempo por paciente com as anomalias destacadas."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem janela: gera apenas arquivos
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from medmonitor.config.settings import SignalSpec  # noqa: E402
from medmonitor.core.models import AnomalyEvent, Modality, Severity  # noqa: E402

_SEVERITY_COLOR = {
    Severity.LOW: "#9ecae1",
    Severity.MEDIUM: "#fdd835",
    Severity.HIGH: "#fb8c00",
    Severity.CRITICAL: "#e53935",
}


def plot_top_patients(
    vitals: pd.DataFrame,
    events: list[AnomalyEvent],
    specs: dict[str, SignalSpec],
    output_dir: Path,
    top_n: int = 3,
    min_severity: Severity = Severity.HIGH,
) -> list[Path]:
    """Um gráfico por internação com mais eventos graves de sinais vitais."""
    vital_events = [
        e for e in events if e.modality == Modality.VITALS and e.severity >= min_severity
    ]
    ranking = Counter(e.stay_id for e in vital_events).most_common(top_n)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for stay_id, count in ranking:
        path = plots_dir / f"estadia_{stay_id}.png"
        _plot_stay(vitals, vital_events, specs, stay_id, count, path)
        files.append(path)
    return files


def _plot_stay(
    vitals: pd.DataFrame,
    events: list[AnomalyEvent],
    specs: dict[str, SignalSpec],
    stay_id: int,
    n_events: int,
    path: Path,
) -> None:
    stay = vitals.loc[vitals["stay_id"] == stay_id]
    fig, axes = plt.subplots(len(specs), 1, figsize=(11, 2.0 * len(specs)), sharex=True)
    for ax, spec in zip(axes, specs.values(), strict=True):
        series = stay.loc[stay["signal"] == spec.name]
        ax.plot(series["time"], series["value"], color="#1f4e79", linewidth=1)
        for event in (e for e in events if e.stay_id == stay_id and e.signal in (spec.name, "multivariate")):
            ax.axvspan(
                event.start - pd.Timedelta(minutes=20),
                event.end + pd.Timedelta(minutes=20),
                color=_SEVERITY_COLOR[event.severity],
                alpha=0.45,
            )
        ax.set_ylabel(f"{spec.name.upper()}\n({spec.unit})", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_title(f"Internação UTI {stay_id} - {n_events} eventos de severidade alta+")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
