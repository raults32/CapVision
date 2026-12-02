"""Gráficas del entrenamiento y de la evaluación (Matplotlib, sin ventana).

Solo se grafican valores registrados en ``history`` o calculados a partir de
predicciones reales; si faltan datos, la gráfica se omite y se informa por qué.

Paleta (apta para daltonismo, igual que el reporte del dataset):
- azul ``#257de0``: entrenamiento / clase buenas
- naranja ``#f47230``: validación / clase malas
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

# (archivo, título, clave de entrenamiento, clave de validación, eje y)
CURVES = (
    ("accuracy.png", "Exactitud", "accuracy", "val_accuracy", "exactitud"),
    ("loss.png", "Pérdida (entropía cruzada binaria)", "loss", "val_loss", "pérdida"),
    ("precision.png", "Precision (buenas = positiva)", "precision", "val_precision", "precision"),
    ("recall.png", "Recall (buenas = positiva)", "recall", "val_recall", "recall"),
    ("auc.png", "AUC-ROC", "auc", "val_auc", "AUC"),
    ("learning_rate.png", "Tasa de aprendizaje", "learning_rate", None, "learning rate"),
)


def _style(ax, title: str, xlabel: str, ylabel: str, subtitle: str = "") -> None:
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def _finite(values) -> bool:
    return bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def plot_history(history: dict, out_dir: Path, run_id: str, best_epoch: int | None = None) -> dict:
    """Genera las 6 curvas de aprendizaje. Devuelve ``{"created": [...], "skipped": {archivo: motivo}}``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created, skipped = [], {}
    epochs = len(history.get("loss", []))
    for filename, title, train_key, val_key, ylabel in CURVES:
        train = history.get(train_key)
        val = history.get(val_key) if val_key else None
        if epochs < 1 or not train:
            skipped[filename] = "no hay épocas registradas"
            continue
        if not _finite(train) or (val is not None and not _finite(val)):
            skipped[filename] = "hay valores NaN o infinitos"
            continue
        x = np.arange(1, len(train) + 1)
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
        label_train = "entrenamiento" if val_key else "learning rate"
        ax.plot(x, train, color=BLUE, linewidth=2, marker="o", markersize=4, label=label_train)
        if val is not None:
            ax.plot(x, val, color=ORANGE, linewidth=2, marker="o", markersize=4, label="validación")
        if best_epoch:
            ax.axvline(best_epoch, color=MUTED, linestyle="--", linewidth=1, label=f"mejor época ({best_epoch})")
        if train_key == "learning_rate":
            ax.set_yscale("log")
        ax.set_xlim(0.5, len(train) + 0.5)
        ax.xaxis.get_major_locator().set_params(integer=True)
        _style(ax, title, f"época (1-{len(train)})", ylabel, f"experimento {run_id}")
        ax.legend(frameon=False, labelcolor=INK)
        fig.tight_layout()
        path = out_dir / filename
        fig.savefig(path)
        plt.close(fig)
        created.append(path)
    return {"created": created, "skipped": skipped}


def diagnose_learning(history: dict) -> dict:
    """Diagnóstico ORIENTATIVO de sobreajuste/subajuste a partir de las curvas reales.

    Reglas (umbrales heurísticos, documentados en docs/entrenamiento.md):
    - Sobreajuste: la pérdida de entrenamiento baja mientras la de validación
      termina >10 % por encima de su mínimo, o la exactitud de entrenamiento
      supera a la de validación en más de 0.15.
    - Subajuste: exactitud final < 0.70 en entrenamiento y validación.
    - Estancamiento: la pérdida de entrenamiento mejora menos de 2 %.
    - Inestabilidad: la pérdida de validación oscila más de 25 % de su media.
    """
    loss, val_loss = history.get("loss", []), history.get("val_loss", [])
    acc, val_acc = history.get("accuracy", []), history.get("val_accuracy", [])
    findings, recommendations = [], []
    if len(loss) < 3 or not _finite(loss) or not _finite(val_loss):
        return {"findings": ["Muy pocas épocas válidas para diagnosticar el aprendizaje."],
                "recommendations": [], "flags": {}}
    flags = {
        "overfitting": (loss[-1] < loss[0] and val_loss[-1] > 1.10 * min(val_loss))
        or (bool(acc) and bool(val_acc) and acc[-1] - val_acc[-1] > 0.15),
        "underfitting": bool(acc) and bool(val_acc) and acc[-1] < 0.70 and val_acc[-1] < 0.70,
        "stagnation": (loss[0] - min(loss)) / max(loss[0], 1e-12) < 0.02,
        "unstable": float(np.std(np.diff(val_loss))) > 0.25 * float(np.mean(val_loss)),
    }
    if flags["overfitting"]:
        findings.append("Posible sobreajuste: la validación empeora mientras el entrenamiento mejora.")
        recommendations += ["Aumentar la diversidad del dataset (más taparrosca físicas y lotes).",
                            "Probar más Dropout o un aumento de datos algo mayor (un experimento por cambio)."]
    if flags["underfitting"]:
        findings.append("Posible subajuste: rendimiento bajo en entrenamiento y validación.")
        recommendations += ["Revisar la calidad de las etiquetas y la visibilidad de los defectos.",
                            "Probar más capacidad (filtros) o mayor resolución si los defectos son pequeños.",
                            "Probar otra tasa de aprendizaje."]
    if flags["stagnation"]:
        findings.append("Aprendizaje estancado: la pérdida de entrenamiento casi no bajó.")
        recommendations.append("Revisar la tasa de aprendizaje y que las imágenes tengan información útil.")
    if flags["unstable"]:
        findings.append("La pérdida de validación varía mucho entre épocas (validación pequeña o lr alta).")
        recommendations.append("Ampliar el conjunto de validación o reducir la tasa de aprendizaje.")
    if not findings:
        findings.append("Sin señales claras de sobreajuste, subajuste ni inestabilidad en las curvas.")
    return {"findings": findings, "recommendations": recommendations, "flags": flags}


# ---------------------------------------------------------------------------
# Gráficas de evaluación
# ---------------------------------------------------------------------------

def plot_confusion(matrix: np.ndarray, path: Path, title: str, normalized: bool = False) -> Path:
    """Matriz 2x2 con filas = real y columnas = predicción, en orden [malas(0), buenas(1)]."""
    names = ["malas (0)", "buenas (1)"]
    cells = [["VN: mala rechazada", "FP: mala APROBADA"], ["FN: buena rechazada", "VP: buena aprobada"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=120)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalized else max(1, matrix.max()))
    for i in range(2):
        for j in range(2):
            value = f"{matrix[i, j]:.2f}" if normalized else f"{int(matrix[i, j])}"
            dark = matrix[i, j] > (0.5 if normalized else matrix.max() / 2)
            ax.text(j, i, f"{value}\n{cells[i][j]}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK)
    ax.set_xticks([0, 1], [f"predicha {n}" for n in names])
    ax.set_yticks([0, 1], [f"real {n}" for n in names])
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_curve(x, y, path: Path, title: str, xlabel: str, ylabel: str, label: str,
               color: str = BLUE, diagonal: bool = False, baseline: float | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=120)
    ax.plot(x, y, color=color, linewidth=2, label=label)
    if diagonal:
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="azar")
    if baseline is not None:
        ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1, label=f"azar ({baseline:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right" if diagonal else "lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_threshold_sweep(rows: list[dict], path: Path, selected: float, default: float = 0.5) -> Path:
    """Cómo cambian las métricas al mover el umbral (solo validación)."""
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 5.4), dpi=120)
    ax.plot(t, [r["defect_approval_rate"] for r in rows], color=ORANGE, linewidth=2,
            label="tasa de malas aprobadas (FP / (FP+VN))")
    ax.plot(t, [r["good_rejection_rate"] for r in rows], color=BLUE, linewidth=2,
            label="tasa de buenas rechazadas (FN / (FN+VP))")
    ax.plot(t, [r["f1"] if r["f1"] is not None else np.nan for r in rows], color=MUTED, linewidth=1.5,
            linestyle=":", label="F1 (buenas)")
    ax.axvline(default, color=GRID, linewidth=2, label=f"umbral inicial {default}")
    ax.axvline(selected, color=INK, linestyle="--", linewidth=1.2, label=f"umbral elegido {selected:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Efecto del umbral de decisión (conjunto de validación)", "umbral (score ≥ umbral → buena)", "tasa")
    ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_score_histogram(scores, labels, path: Path, threshold: float, title: str) -> Path:
    scores, labels = np.asarray(scores), np.asarray(labels)
    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.hist(scores[labels == 1], bins=bins, color=BLUE, alpha=0.75, label="buenas reales", edgecolor="white")
    ax.hist(scores[labels == 0], bins=bins, color=ORANGE, alpha=0.75, label="malas reales", edgecolor="white")
    ax.axvline(threshold, color=INK, linestyle="--", linewidth=1.2, label=f"umbral {threshold:.2f}")
    _style(ax, title, "score del modelo (salida sigmoide)", "imágenes")
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
