"""Optimización del umbral de decisión, SOLO con el conjunto de validación.

La CNN entrega un score sigmoide ``s`` en [0, 1]; la decisión es
``s >= umbral -> buena (1)``. Mover el umbral cambia el equilibrio entre:

- defectuosas aprobadas (FP): error crítico del proyecto;
- buenas rechazadas (FN): desperdicio.

Criterios disponibles:
- ``max_fpr`` (por defecto): entre los umbrales cuya tasa de defectuosas
  aprobadas FP/(FP+VN) sea <= ``max_fpr``, elegir el que rechace MENOS buenas
  (mayor recall). Así se limita el error crítico sin rechazar todo.
- ``youden``: máximo de recall + especificidad - 1.
- ``f1``: máximo F1 de la clase buenas.

El score no se considera una probabilidad calibrada: la evaluación reporta el
puntaje de Brier y una tabla de calibración para comprobarlo.
"""

from __future__ import annotations

import numpy as np

from software import config

CRITERIA = ("max_fpr", "youden", "f1")


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def confusion_counts(y_true, scores, threshold: float) -> dict[str, int]:
    """VP, VN, FP, FN con buenas (1) como clase positiva."""
    y = np.asarray(y_true).astype(int).ravel()
    pred = (np.asarray(scores).ravel() >= threshold).astype(int)
    return {
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),   # mala aprobada
        "fn": int(((pred == 0) & (y == 1)).sum()),   # buena rechazada
    }


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    """Métricas para un umbral. ``None`` cuando el denominador es 0 (falta una clase o una predicción)."""
    c = confusion_counts(y_true, scores, threshold)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else (
        0.0 if precision is not None and recall is not None else None)
    return {
        "threshold": round(float(threshold), 6),
        **c,
        "accuracy": _div(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": _div(tn, tn + fp),
        "defect_approval_rate": _div(fp, fp + tn),      # FP / (FP + VN)
        "defect_detection_rate": _div(tn, tn + fp),     # VN / (VN + FP)
        "good_rejection_rate": _div(fn, fn + tp),       # FN / (FN + VP)
        "defects_approved": fp,
        "goods_rejected": fn,
    }


def threshold_grid(step: float = config.THRESHOLD_STEP) -> np.ndarray:
    if not 0 < step < 0.5:
        raise ValueError("El incremento del umbral debe estar en (0, 0.5).")
    return np.round(np.arange(step, 1.0, step), 6)


def sweep(y_true, scores, step: float = config.THRESHOLD_STEP) -> list[dict]:
    y = np.asarray(y_true).ravel()
    if y.size == 0:
        raise ValueError("No hay predicciones para analizar umbrales.")
    if len(set(y.tolist())) < 2:
        raise ValueError("La validación necesita ambas clases para elegir un umbral.")
    return [threshold_metrics(y, scores, t) for t in threshold_grid(step)]


def select_threshold(
    rows: list[dict],
    criterion: str = config.THRESHOLD_CRITERION,
    max_fpr: float = config.MAX_DEFECT_APPROVAL_RATE,
    min_recall: float = config.MIN_GOOD_RECALL,
) -> dict:
    """Elige el umbral según el criterio. Devuelve umbral, motivo y advertencias."""
    if criterion not in CRITERIA:
        raise ValueError(f"Criterio desconocido '{criterion}'. Use {CRITERIA}.")
    warnings: list[str] = []
    rec = lambda r: r["recall"] or 0.0                        # noqa: E731
    fpr = lambda r: r["defect_approval_rate"] if r["defect_approval_rate"] is not None else 1.0  # noqa: E731
    near_half = lambda r: -abs(r["threshold"] - 0.5)          # noqa: E731  desempate estable

    if criterion == "max_fpr":
        ok = [r for r in rows if fpr(r) <= max_fpr]
        if ok:
            best = max(ok, key=lambda r: (rec(r), -fpr(r), near_half(r)))
            reason = (f"menor rechazo de buenas con tasa de defectuosas aprobadas <= {max_fpr:.2%} "
                      f"(obtenida {fpr(best):.2%})")
        else:
            best = min(rows, key=lambda r: (fpr(r), -rec(r)))
            reason = f"ningún umbral logra <= {max_fpr:.2%} de defectuosas aprobadas; se eligió el mínimo posible"
            warnings.append(reason)
    elif criterion == "youden":
        best = max(rows, key=lambda r: (rec(r) + (r["specificity"] or 0.0) - 1, near_half(r)))
        reason = "máximo índice de Youden (recall + especificidad - 1)"
    else:
        best = max(rows, key=lambda r: ((r["f1"] or 0.0), near_half(r)))
        reason = "máximo F1 de la clase buenas"
    if rec(best) < min_recall:
        warnings.append(f"Con este umbral solo se aprueba el {rec(best):.1%} de las buenas "
                        f"(mínimo deseado {min_recall:.0%}): el modelo no separa bien las clases.")
    return {"threshold": best["threshold"], "criterion": criterion, "reason": reason,
            "warnings": warnings, "metrics": best,
            "params": {"max_fpr": max_fpr, "min_recall": min_recall}}


def compare(y_true, scores, selected: float, default: float = config.DECISION_THRESHOLD) -> dict:
    """Métricas con el umbral inicial y con el elegido (mismo conjunto de validación)."""
    return {"initial": threshold_metrics(y_true, scores, default),
            "selected": threshold_metrics(y_true, scores, selected)}
