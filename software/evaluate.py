"""Evaluación de un modelo entrenado.

    python -m software.evaluate --split validation            # diagnóstico y base del umbral
    python -m scripts.optimize_threshold                      # elige y CONGELA el umbral (validación)
    python -m software.evaluate --split test                  # evaluación final independiente
    python -m software.evaluate --split test --promote        # copia el modelo a models/

Protecciones del conjunto de prueba:
- ``test`` solo se evalúa con el umbral CONGELADO en ``evaluation/threshold.json``
  (elegido con validación). No se acepta ``--threshold`` para test.
- Se verifica que los manifiestos no cambiaron desde el entrenamiento (hash).
- Cada evaluación en test queda registrada; repetirla exige ``--force-retest`` y
  se documenta que el resultado ya no es una estimación independiente.

Convención: buenas = 1 = clase positiva. FP = mala aprobada (error crítico).

MAPA (EXAMEN FINAL):
    predict_split() ...... la red responde las 40 fotos de prueba (sin aprender nada)
    compute_metrics() .... exactitud, precisión, recall, F1, ROC-AUC, malas aprobadas...
    evaluate_run() ....... examen completo: predicciones + métricas + gráficas + errores
    promote_model() ...... copia el modelo aprobado a models/ (el que usa la app)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn import metrics as skm

from software import config
from software import data_pipeline as dp
from software import error_analysis as ea
from software import experiment_manager as em
from software import model as cnn
from software import threshold_optimizer as to
from software import training_visualizer as tv
from software.preprocessing import CapROI, uses_normalized_input

SPLITS = ("validation", "test")


class EvaluationError(RuntimeError):
    """La evaluación no puede realizarse de forma válida."""


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def _clean(value):
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else round(value, 6)


def calibration_table(y_true, scores, bins: int = 5) -> list[dict]:
    """Score medio frente a fracción real de buenas por intervalo (comprobación de calibración)."""
    y, s = np.asarray(y_true).ravel(), np.asarray(scores).ravel()
    edges = np.linspace(0, 1, bins + 1)
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        if mask.any():
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(mask.sum()),
                          "mean_score": round(float(s[mask].mean()), 4),
                          "fraction_good": round(float(y[mask].mean()), 4)})
    return table


def compute_metrics(y_true, scores, threshold: float) -> dict:
    """Todas las métricas pedidas. Las no calculables quedan en ``None`` con su motivo en ``undefined``."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.size == 0:
        raise EvaluationError("No hay imágenes para evaluar.")
    base = to.threshold_metrics(y, s, threshold)
    tp, tn, fp, fn = base["tp"], base["tn"], base["fp"], base["fn"]
    both = len(set(y.tolist())) == 2
    undefined: dict[str, str] = {}
    m = {
        "n_images": int(y.size),
        "n_buenas": int((y == 1).sum()),
        "n_malas": int((y == 0).sum()),
        "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": base["accuracy"],
        "precision": base["precision"],
        "recall": base["recall"],
        "f1": base["f1"],
        "specificity": base["specificity"],
        "false_positive_rate": base["defect_approval_rate"],
        "false_negative_rate": base["good_rejection_rate"],
        "defect_approval_rate": base["defect_approval_rate"],
        "defect_detection_rate": base["defect_detection_rate"],
        "good_rejection_rate": base["good_rejection_rate"],
        "balanced_accuracy": (base["recall"] + base["specificity"]) / 2
        if base["recall"] is not None and base["specificity"] is not None else None,
        "roc_auc": skm.roc_auc_score(y, s) if both else None,
        "average_precision": skm.average_precision_score(y, s) if both else None,
        # Detección de DEFECTOS como clase positiva: etiquetas invertidas y score de defecto = 1 - s.
        "average_precision_defects": skm.average_precision_score(1 - y, 1 - s) if both else None,
        "brier_score": skm.brier_score_loss(y, s),
    }
    for key in ("precision", "recall", "f1", "specificity", "false_positive_rate", "false_negative_rate",
                "balanced_accuracy", "defect_approval_rate", "defect_detection_rate", "good_rejection_rate"):
        if m[key] is None:
            undefined[key] = "denominador cero: falta una clase real o ninguna imagen se predijo en una clase"
    if not both:
        for key in ("roc_auc", "average_precision", "average_precision_defects"):
            undefined[key] = "requiere imágenes de ambas clases"
    m = {k: (_clean(v) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}
    m["undefined"] = undefined
    m["calibration"] = calibration_table(y, s)
    report = skm.classification_report(y, (s >= threshold).astype(int), labels=[0, 1],
                                       target_names=["malas (0)", "buenas (1)"], output_dict=True,
                                       zero_division=np.nan)
    m["per_class"] = {name: {k: _clean(v) for k, v in vals.items()}
                      for name, vals in report.items() if name in ("malas (0)", "buenas (1)")}
    return m


def confusion_matrix(y_true, scores, threshold: float) -> np.ndarray:
    """Filas = real, columnas = predicción, orden [malas(0), buenas(1)]."""
    y = np.asarray(y_true).astype(int).ravel()
    pred = (np.asarray(scores).ravel() >= threshold).astype(int)
    return skm.confusion_matrix(y, pred, labels=[0, 1])


# ---------------------------------------------------------------------------
# Predicción sobre un manifiesto
# ---------------------------------------------------------------------------

# =============================================================================
# EXAMEN: la red responde las fotos de un conjunto (validation o test)
# Con split='test' son las 40 fotos que la red nunca vio al entrenar.
# =============================================================================
def predict_split(model, split: str, splits_dir: Path, dataset_dir: Path,
                  batch_size: int = config.BATCH_SIZE, *, preprocessing: CapROI | None = None) -> list[dict]:
    """Scores del modelo para cada imagen del conjunto (sin aumento, orden fijo)."""
    samples = dp.load_split_samples((split,), splits_dir, dataset_dir)[split]
    rows = {r["image_id"]: r for r in dp.read_manifest(Path(splits_dir) / f"{split}.csv")}
    # Resolución del propio modelo: un experimento puede entrenarse con otra entrada que config.py.
    if uses_normalized_input(model) != (preprocessing is not None):
        raise EvaluationError("El perfil de preprocesamiento del experimento no coincide con el modelo.")
    ds = dp.make_dataset(samples, batch_size, training=False, image_size=tuple(int(d) for d in model.input_shape[1:3]),
                         preprocessing=preprocessing)
    scores = np.asarray(model.predict(ds, verbose=0)).ravel()
    if scores.shape[0] != len(samples) or not np.all(np.isfinite(scores)):
        raise EvaluationError("Las predicciones no son válidas (cantidad distinta o valores no finitos).")
    return [{"image_id": s.image_id, "cap_id": rows[s.image_id].get("cap_id", ""),
             "relative_path": rows[s.image_id]["relative_path"], "label": s.label, "score": float(score)}
            for s, score in zip(samples, scores)]


def check_manifests_unchanged(exp: em.Experiment, splits_dir: Path) -> None:
    """Falla si train/validation/test cambiaron desde el entrenamiento (evita evaluar con otra división)."""
    recorded = exp.load_config().get("manifest_sha256", {})
    current = em.manifest_hashes(splits_dir)
    changed = [n for n, h in recorded.items() if h and h != current.get(n)]
    if changed:
        raise EvaluationError(f"Los manifiestos {changed} cambiaron desde el entrenamiento de {exp.run_id}. "
                              "Las métricas no serían comparables: entrene un experimento nuevo.")


def _write_predictions(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "cap_id", "relative_path", "label", "score"])
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(path: Path) -> list[dict]:
    reader = csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8")))
    return [dict(r, label=int(r["label"]), score=float(r["score"])) for r in reader]


# ---------------------------------------------------------------------------
# Evaluación completa
# ---------------------------------------------------------------------------

def resolve_threshold(exp: em.Experiment, split: str, threshold: float | None,
                      allow_default_threshold: bool) -> tuple[float, str]:
    frozen = exp.read_json("evaluation/threshold.json")
    if split == "test":
        if threshold is not None:
            raise EvaluationError("No se acepta --threshold para test: el umbral debe elegirse con validación "
                                  "(python -m scripts.optimize_threshold) y quedar congelado.")
        if frozen:
            return float(frozen["selected_threshold"]), "congelado (elegido con validación)"
        if allow_default_threshold:
            return config.DECISION_THRESHOLD, "inicial (no optimizado; autorizado con --allow-default-threshold)"
        raise EvaluationError("No hay umbral congelado. Ejecute primero python -m scripts.optimize_threshold "
                              "o use --allow-default-threshold para evaluar con 0.5.")
    if threshold is not None:
        return float(threshold), "indicado por el usuario"
    if frozen:
        return float(frozen["selected_threshold"]), "congelado (elegido con validación)"
    return config.DECISION_THRESHOLD, "inicial (provisional)"


def evaluate_run(
    split: str = "validation",
    run: str = "latest",
    threshold: float | None = None,
    allow_default_threshold: bool = False,
    force_retest: bool = False,
    gallery: bool = True,
    experiments_dir: Path = config.EXPERIMENTS_DIR,
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
) -> dict:
    """Evalúa el mejor modelo de un experimento sobre ``validation`` o ``test`` y escribe los reportes."""
    if split not in SPLITS:
        raise EvaluationError(f"Conjunto inválido '{split}'. Use {SPLITS} (train no es una evaluación).")
    exp = em.open_experiment(run, experiments_dir, require_completed=True)
    cfg = exp.load_config()
    check_manifests_unchanged(exp, splits_dir)
    if split == "test" and cfg.get("test_evaluations") and not force_retest:
        raise EvaluationError(f"{exp.run_id} ya fue evaluado en test {len(cfg['test_evaluations'])} vez/veces. "
                              "Repetir requiere --force-retest y el resultado dejará de ser independiente.")
    thr, thr_source = resolve_threshold(exp, split, threshold, allow_default_threshold)

    # --- EXAMEN FINAL: cargar el modelo entrenado y responder las fotos del conjunto ---
    model = cnn.load_model(exp.best_model_path)
    preprocessing = CapROI.from_metadata(cfg.get("preprocessing", {}))
    preds = predict_split(model, split, splits_dir, dataset_dir, preprocessing=preprocessing)
    y = np.array([p["label"] for p in preds])
    s = np.array([p["score"] for p in preds])
    # --- CALIFICACIÓN: comparar respuestas contra las etiquetas reales ---
    metrics = compute_metrics(y, s, thr)

    # --- REPORTES: matriz de confusión, curva ROC, galería de errores ---
    out = exp.evaluation_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_predictions(preds, out / f"predictions_{split}.csv")
    cm = confusion_matrix(y, s, thr)
    plots = [
        tv.plot_confusion(cm, out / f"confusion_{split}.png", f"Matriz de confusión – {split} (umbral {thr:.2f})"),
        tv.plot_confusion(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), out / f"confusion_{split}_norm.png",
                          f"Matriz normalizada por clase real – {split}", normalized=True),
        tv.plot_score_histogram(s, y, out / f"scores_{split}.png", thr, f"Distribución de scores – {split}"),
    ]
    if metrics["roc_auc"] is not None:
        fpr, tpr, _ = skm.roc_curve(y, s)
        plots.append(tv.plot_curve(fpr, tpr, out / f"roc_{split}.png", f"Curva ROC – {split}",
                                   "tasa de malas aprobadas (FPR)", "tasa de buenas aprobadas (recall)",
                                   f"buenas = positiva, AUC {metrics['roc_auc']:.3f}", diagonal=True))
        prec, rec, _ = skm.precision_recall_curve(y, s)
        plots.append(tv.plot_curve(rec, prec, out / f"pr_buenas_{split}.png",
                                   f"Precision-Recall (buenas = positiva) – {split}", "recall", "precision",
                                   f"AP {metrics['average_precision']:.3f}", baseline=float(y.mean())))
        prec_d, rec_d, _ = skm.precision_recall_curve(1 - y, 1 - s)
        plots.append(tv.plot_curve(rec_d, prec_d, out / f"pr_malas_{split}.png",
                                   f"Precision-Recall (malas = positiva, score 1-s) – {split}", "recall de defectos",
                                   "precision de defectos", f"AP {metrics['average_precision_defects']:.3f}",
                                   color=tv.ORANGE, baseline=float(1 - y.mean())))
    report_txt = skm.classification_report(y, (s >= thr).astype(int), labels=[0, 1],
                                           target_names=["malas (0)", "buenas (1)"], zero_division=0, digits=4)
    (out / f"classification_report_{split}.txt").write_text(report_txt, encoding="utf-8")

    rows = ea.classify_rows(preds, thr, ea.load_defect_types(Path(dataset_dir) / "metadata" / "images.csv"))
    ea.add_quality(rows, dataset_dir)
    ea.write_csv(rows, out / f"errors_{split}.csv")
    errors = ea.summarize(rows)
    gallery_path = ea.make_gallery(rows, dataset_dir, out / f"gallery_{split}.png") if gallery else None

    result = {
        "run_id": exp.run_id, "split": split, "evaluated": datetime.now().isoformat(timespec="seconds"),
        "threshold": thr, "threshold_source": thr_source, "metrics": metrics,
        "confusion_matrix": {"labels": ["malas (0)", "buenas (1)"], "rows_real_cols_pred": cm.tolist()},
        "error_analysis": errors, "plots": [p.name for p in plots],
        "gallery": gallery_path.name if gallery_path else None,
        "model_sha256": hashlib.sha256(exp.best_model_path.read_bytes()).hexdigest(),
    }
    if split == "test":
        history = cfg.get("test_evaluations") or []
        history.append({"date": result["evaluated"], "threshold": thr, "forced": bool(history)})
        exp.update(test_evaluations=history)
        result["independent"] = len(history) == 1
        if not result["independent"]:
            result["warning"] = ("Evaluación repetida en test: ya no es una estimación independiente; "
                                 "se necesitaría un nuevo conjunto de prueba.")
    exp.write_json(f"evaluation/metrics_{split}.json", result)
    return result


# ---------------------------------------------------------------------------
# Promoción del modelo a models/
# ---------------------------------------------------------------------------

def promotion_status(test_metrics: dict, test_caps: dict[str, int]) -> tuple[str, list[str]]:
    """``aprobado_prototipo`` solo si se cumplen los criterios provisionales; si no, ``experimental``."""
    reasons = []
    for label, n in test_caps.items():
        if n < config.PROMOTION_MIN_TEST_CAPS_PER_CLASS:
            reasons.append(f"test tiene {n} taparroscas '{label}' (< {config.PROMOTION_MIN_TEST_CAPS_PER_CLASS})")
    far = test_metrics.get("defect_approval_rate")
    if far is None or far > config.PROMOTION_MAX_DEFECT_APPROVAL_RATE:
        reasons.append(f"tasa de defectuosas aprobadas {far} > {config.PROMOTION_MAX_DEFECT_APPROVAL_RATE}")
    recall = test_metrics.get("recall")
    if recall is None or recall < config.PROMOTION_MIN_GOOD_RECALL:
        reasons.append(f"recall de buenas {recall} < {config.PROMOTION_MIN_GOOD_RECALL}")
    return ("experimental" if reasons else "aprobado_prototipo"), reasons


def promote_model(run: str = "latest", experiments_dir: Path = config.EXPERIMENTS_DIR,
                  models_dir: Path = config.MODELS_DIR) -> dict:
    """Copia el modelo evaluado a ``models/`` conservando la versión anterior."""
    exp = em.open_experiment(run, experiments_dir, require_completed=True)
    val = exp.read_json("evaluation/metrics_validation.json")
    test = exp.read_json("evaluation/metrics_test.json")
    thr = exp.read_json("evaluation/threshold.json")
    if not test:
        raise EvaluationError("El modelo no se ha evaluado en test: no puede promoverse.")
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / config.MODEL_PATH.name

    # Verificar que el modelo se guarda, carga y predice igual antes de promoverlo.
    model = cnn.load_model(exp.best_model_path)
    # Forma real del modelo (no la de config): la resolución puede haberse cambiado al entrenar.
    probe = np.random.default_rng(config.RANDOM_SEED).integers(0, 256, (4, *model.input_shape[1:]))
    probe = probe.astype(np.float32)
    if uses_normalized_input(model):
        probe /= 255
    tmp_copy = exp.path / "evaluation" / "promotion_check.keras"
    model.save(tmp_copy)
    same = np.allclose(model.predict(probe, verbose=0), cnn.load_model(tmp_copy).predict(probe, verbose=0), atol=1e-6)
    tmp_copy.unlink()
    if not same:
        raise EvaluationError("El modelo guardado y recargado no produce los mismos resultados.")

    previous = None
    if target.exists():                                       # conservar versión anterior
        old_meta = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8")) \
            if (models_dir / "metadata.json").is_file() else {}
        version_dir = models_dir / "versions" / (old_meta.get("experiment_id") or datetime.now().strftime("%Y%m%d_%H%M%S"))
        version_dir.mkdir(parents=True, exist_ok=True)
        for name in (target.name, "metadata.json", "class_mapping.json", "evaluation_summary.json"):
            if (models_dir / name).is_file():
                shutil.copy2(models_dir / name, version_dir / name)
        previous = str(version_dir)

    cfg = exp.load_config()
    test_caps = cfg.get("dataset", {}).get("test", {}).get("caps", {})
    status, reasons = promotion_status(test["metrics"], test_caps)
    shutil.copy2(exp.best_model_path, target)
    meta = cnn.build_metadata(model, [cnn.STATE_BUILT, cnn.STATE_COMPILED, cnn.STATE_TRAINED, cnn.STATE_VALIDATED],
                              model_file=target.name,
                              preprocessing=CapROI.from_metadata(cfg.get("preprocessing", {})))
    meta.update({
        "experiment_id": exp.run_id,
        "training_date": cfg.get("created"),
        "decision_threshold": test["threshold"],
        "threshold_status": thr["criterion"] if thr else "inicial (no optimizado)",
        "validation_metrics": val["metrics"] if val else None,
        "validation_metrics_at_selected_threshold": thr["comparison"]["selected"] if thr else None,
        "test_metrics": test["metrics"],
        "images_used": {k: v["images"] for k, v in cfg.get("dataset", {}).items()},
        "training_status": "entrenado",
        "evaluation_status": "evaluado en test" + ("" if test.get("independent", True) else " (repetido)"),
        "model_status": status,
        "status_reasons": reasons,
        "known_limitations": [
            "Evaluado solo con el dataset y el montaje del proyecto; no garantiza aptitud industrial.",
            "El score sigmoide no está necesariamente calibrado (ver tabla de calibración).",
            *reasons,
        ],
    })
    cnn.write_metadata(meta, models_dir / "metadata.json")
    cnn.write_metadata({"class_mapping": dict(config.CLASS_MAPPING), "positive_class": "buenas",
                        "decision": "score >= umbral -> 1 (buenas, aprobada)",
                        "threshold": test["threshold"]}, models_dir / "class_mapping.json")
    cnn.write_metadata({"experiment_id": exp.run_id, "model_status": status, "threshold": test["threshold"],
                        "validation": val["metrics"] if val else None, "test": test["metrics"],
                        "test_independent": test.get("independent", True)}, models_dir / "evaluation_summary.json")
    return {"model_path": str(target), "status": status, "reasons": reasons, "previous_version": previous}


# ---------------------------------------------------------------------------
# Línea de comandos
# ---------------------------------------------------------------------------

def print_evaluation(result: dict) -> None:
    m = result["metrics"]
    fmt = lambda v: "n/d" if v is None else f"{v:.4f}"  # noqa: E731
    print("=" * 64)
    print(f"Evaluación {result['split'].upper()} – {result['run_id']}")
    print(f"Umbral {result['threshold']:.2f} ({result['threshold_source']})   imágenes {m['n_images']} "
          f"(buenas {m['n_buenas']}, malas {m['n_malas']})")
    cm = result["confusion_matrix"]["rows_real_cols_pred"]
    print("                 pred. mala  pred. buena")
    print(f"real mala (0)    {cm[0][0]:>10}  {cm[0][1]:>11}   <- FP = malas aprobadas")
    print(f"real buena (1)   {cm[1][0]:>10}  {cm[1][1]:>11}")
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "roc_auc",
                "average_precision", "average_precision_defects", "defect_approval_rate",
                "defect_detection_rate", "good_rejection_rate", "brier_score"):
        print(f"  {key:<27} {fmt(m.get(key))}")
    for key, why in m["undefined"].items():
        print(f"  (no calculable) {key}: {why}")
    e = result["error_analysis"]
    print(f"Errores: {e['defects_approved']} malas aprobadas, {e['goods_rejected']} buenas rechazadas, "
          f"{e['near_threshold']} casos cercanos al umbral, {len(e['possible_label_issues'])} etiquetas a revisar")
    if result.get("warning"):
        print(f"AVISO: {result['warning']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa el mejor modelo de un experimento.")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--run", default="latest", help="identificador del experimento (por defecto el último completado)")
    parser.add_argument("--threshold", type=float, help="umbral (solo validación)")
    parser.add_argument("--allow-default-threshold", action="store_true", help="evaluar test con 0.5 sin optimizar")
    parser.add_argument("--force-retest", action="store_true", help="repetir la evaluación en test (se registra)")
    parser.add_argument("--no-gallery", action="store_true", help="no generar la galería de errores")
    parser.add_argument("--promote", action="store_true", help="tras evaluar test, copiar el modelo a models/")
    args = parser.parse_args(argv)
    if args.promote and args.split != "test":
        parser.error("--promote solo se permite con --split test")
    try:
        result = evaluate_run(args.split, args.run, args.threshold, args.allow_default_threshold,
                              args.force_retest, gallery=not args.no_gallery)
        print_evaluation(result)
        if args.promote:
            promo = promote_model(args.run)
            print(f"Modelo copiado a {promo['model_path']} con estado '{promo['status']}'.")
            for reason in promo["reasons"]:
                print(f"  - {reason}")
            if promo["previous_version"]:
                print(f"Versión anterior conservada en {promo['previous_version']}")
    except (EvaluationError, em.ExperimentError, dp.PipelineError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
