"""Rótulos legíveis (pt-BR) para exibir tipos de evento no console e nos relatórios."""

from __future__ import annotations

KIND_LABELS: dict[str, str] = {
    "dose_jump": "Salto de dose entre ordens",
    "dose_outlier": "Dose atípica para o medicamento",
    "new_drug_burst": "Muitos medicamentos novos em 1 dia",
    "prolonged_immobility": "Longo período sem reposicionamento",
    "mobility_regression": "Queda de mobilidade (escala JH-HLM)",
    "movement_burst": "Movimentação intensa (possível agitação)",
}


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, kind)
