"""Elige y congela el umbral de decisión usando SOLO el conjunto de validación.

    python -m scripts.optimize_threshold
    python -m scripts.optimize_threshold --run run_20261201_230000 --step 0.01 --criterion max_fpr --max-fpr 0.05
    python -m scripts.optimize_threshold --criterion youden

Escribe en ``experiments/<run>/evaluation/``:
- ``thresholds_validation.csv``: métricas para cada umbral analizado.
- ``threshold.json``: umbral elegido, criterio, comparación con 0.5 y advertencias.
- ``threshold_sweep.png``: gráfica del efecto del umbral.

Una vez evaluado el conjunto de prueba, el umbral queda congelado y este
script se niega a cambiarlo (cambiarlo exigiría un nuevo conjunto de prueba).
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from software import config  # noqa: E402
from software import data_pipeline as dp  # noqa: E402
from software import experiment_manager as em  # noqa: E402
from software import model as cnn  # noqa: E402
from software import threshold_optimizer as to  # noqa: E402
from software import training_visualizer as tv  # noqa: E402
from software.evaluate import EvaluationError, check_manifests_unchanged, predict_split  # noqa: E402
from software.preprocessing import CapROI  # noqa: E402


def optimize(
    run: str = "latest",
    step: float = config.THRESHOLD_STEP,
    criterion: str = config.THRESHOLD_CRITERION,
    max_fpr: float = config.MAX_DEFECT_APPROVAL_RATE,
    min_recall: float = config.MIN_GOOD_RECALL,
    split: str = "validation",
    experiments_dir: Path = config.EXPERIMENTS_DIR,
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
) -> dict:
    """Barre umbrales sobre validación, elige uno según ``criterion`` y lo congela."""
    if split != "validation":
        raise EvaluationError("El umbral solo puede elegirse con el conjunto de validación (nunca con test).")
    exp = em.open_experiment(run, experiments_dir, require_completed=True)
    if exp.load_config().get("test_evaluations"):
        raise EvaluationError(f"{exp.run_id} ya se evaluó en test: el umbral está congelado. "
                              "Para cambiarlo entrene un experimento nuevo y use un test independiente.")
    check_manifests_unchanged(exp, splits_dir)
    preprocessing = CapROI.from_metadata(exp.load_config().get("preprocessing", {}))
    preds = predict_split(cnn.load_model(exp.best_model_path), "validation", splits_dir, dataset_dir,
                          preprocessing=preprocessing)
    y = np.array([p["label"] for p in preds])
    s = np.array([p["score"] for p in preds])
    rows = to.sweep(y, s, step)
    choice = to.select_threshold(rows, criterion, max_fpr, min_recall)
    comparison = to.compare(y, s, choice["threshold"])

    out = exp.evaluation_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "thresholds_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tv.plot_threshold_sweep(rows, out / "threshold_sweep.png", choice["threshold"], config.DECISION_THRESHOLD)
    data = {
        "run_id": exp.run_id,
        "date": datetime.now().isoformat(timespec="seconds"),
        "split": "validation",
        "n_images": int(y.size),
        "selected_threshold": choice["threshold"],
        "initial_threshold": config.DECISION_THRESHOLD,
        "criterion": criterion,
        "reason": choice["reason"],
        "params": {**choice["params"], "step": step},
        "warnings": choice["warnings"],
        "comparison": comparison,
        "calibration_note": "El score sigmoide no se asume calibrado; ver brier_score y calibration en "
                            "metrics_validation.json.",
        "frozen": True,
    }
    exp.write_json("evaluation/threshold.json", data)
    return data


def print_result(data: dict) -> None:
    fmt = lambda v: "n/d" if v is None else f"{v:.3f}"  # noqa: E731
    print("=" * 64)
    print(f"Umbral elegido con VALIDACIÓN ({data['n_images']} imágenes): {data['selected_threshold']:.2f}")
    print(f"Criterio: {data['criterion']} – {data['reason']}")
    print(f"{'métrica':<26}{'umbral ' + str(data['initial_threshold']):>14}{'umbral elegido':>16}")
    for key in ("accuracy", "precision", "recall", "f1", "specificity", "defect_approval_rate",
                "good_rejection_rate", "defects_approved", "goods_rejected"):
        a, b = data["comparison"]["initial"][key], data["comparison"]["selected"][key]
        print(f"{key:<26}{fmt(a) if isinstance(a, float) or a is None else a:>14}"
              f"{fmt(b) if isinstance(b, float) or b is None else b:>16}")
    for w in data["warnings"]:
        print(f"AVISO: {w}")
    print("El umbral quedó congelado para la evaluación final: python -m software.evaluate --split test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimiza el umbral de decisión con el conjunto de validación.")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--step", type=float, default=config.THRESHOLD_STEP)
    parser.add_argument("--criterion", choices=to.CRITERIA, default=config.THRESHOLD_CRITERION)
    parser.add_argument("--max-fpr", type=float, default=config.MAX_DEFECT_APPROVAL_RATE,
                        help="tasa máxima de defectuosas aprobadas (criterio max_fpr)")
    parser.add_argument("--min-recall", type=float, default=config.MIN_GOOD_RECALL)
    args = parser.parse_args(argv)
    try:
        data = optimize(args.run, args.step, args.criterion, args.max_fpr, args.min_recall)
    except (EvaluationError, em.ExperimentError, dp.PipelineError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print_result(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
