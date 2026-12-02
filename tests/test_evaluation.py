"""Pruebas de evaluación, umbral, análisis de errores, reportes y promoción.

Usan datos SINTÉTICOS; comprueban cálculos y protecciones, no el desempeño real.
"""

import json

import numpy as np
import pytest

from scripts import generate_training_report as gr
from scripts import optimize_threshold as ot
from software import config
from software import error_analysis as ea
from software import evaluate as ev
from software import experiment_manager as em
from software import threshold_optimizer as to
from software import train

Y = np.array([1, 1, 0, 0])
S = np.array([0.9, 0.2, 0.8, 0.1])     # VP, FN, FP, VN con umbral 0.5


# --- Métricas -----------------------------------------------------------------------

def test_metricas_con_valores_conocidos():
    m = ev.compute_metrics(Y, S, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    for key in ("accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy",
                "false_positive_rate", "false_negative_rate"):
        assert m[key] == pytest.approx(0.5), key
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["defect_approval_rate"] == pytest.approx(0.5)     # FP / (FP + VN)
    assert m["defect_detection_rate"] == pytest.approx(0.5)    # VN / (VN + FP)
    assert m["good_rejection_rate"] == pytest.approx(0.5)      # FN / (FN + VP)
    assert m["average_precision"] is not None and m["average_precision_defects"] is not None
    assert set(m["per_class"]) == {"malas (0)", "buenas (1)"}
    assert m["undefined"] == {}


def test_metricas_con_una_sola_clase():
    m = ev.compute_metrics(np.array([1, 1]), np.array([0.9, 0.3]), 0.5)
    assert m["roc_auc"] is None and "roc_auc" in m["undefined"]
    assert m["specificity"] is None and "specificity" in m["undefined"]
    assert m["recall"] == pytest.approx(0.5)


def test_metricas_sin_imagenes():
    with pytest.raises(ev.EvaluationError):
        ev.compute_metrics(np.array([]), np.array([]), 0.5)


def test_matriz_de_confusion_ubica_falsos_positivos():
    cm = ev.confusion_matrix(np.array([0, 0, 0, 1]), np.array([0.9, 0.7, 0.1, 0.8]), 0.5)
    # filas = real [malas, buenas]; columnas = predicción [malas, buenas]
    assert cm.tolist() == [[1, 2], [0, 1]]                     # 2 malas aprobadas = FP en [0][1]


def test_curvas_de_defectos_usan_etiquetas_invertidas():
    y = np.array([1, 1, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    m = ev.compute_metrics(y, s, 0.5)
    assert m["average_precision_defects"] == pytest.approx(1.0)     # la única mala tiene el menor score
    assert m["average_precision"] == pytest.approx(1.0)


def test_calibracion():
    table = ev.calibration_table(np.array([0, 1, 1, 1]), np.array([0.1, 0.9, 0.95, 0.85]), bins=5)
    assert sum(r["count"] for r in table) == 4
    assert table[-1]["fraction_good"] == 1.0


# --- Umbral ----------------------------------------------------------------------

def test_barrido_y_criterio_max_fpr():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.95, 0.9, 0.7, 0.55, 0.6, 0.4, 0.2, 0.1])
    rows = to.sweep(y, s, 0.05)
    assert rows[0]["threshold"] == 0.05 and rows[-1]["threshold"] == 0.95
    choice = to.select_threshold(rows, "max_fpr", max_fpr=0.0, min_recall=0.5)
    assert choice["metrics"]["defects_approved"] == 0                   # ninguna mala aprobada
    assert choice["metrics"]["recall"] == pytest.approx(0.75)          # sin rechazar más buenas de lo necesario
    assert 0.6 < choice["threshold"] <= 0.7
    assert choice["warnings"] == []


def test_umbral_imposible_advierte():
    y = np.array([1, 0])
    s = np.array([0.3, 0.95])                     # la mala tiene más score que cualquier umbral de la rejilla
    choice = to.select_threshold(to.sweep(y, s, 0.1), "max_fpr", max_fpr=0.0, min_recall=0.9)
    assert choice["metrics"]["defects_approved"] == 1
    assert any("ningún umbral" in w for w in choice["warnings"])
    # Y si para no aprobar defectos hay que rechazar casi todas las buenas, también se advierte.
    hard = to.select_threshold(to.sweep(np.array([1, 1, 0]), np.array([0.9, 0.2, 0.5]), 0.1), "max_fpr",
                               max_fpr=0.0, min_recall=0.9)
    assert hard["metrics"]["defects_approved"] == 0
    assert any("solo se aprueba" in w for w in hard["warnings"])


@pytest.mark.parametrize("criterion", ["youden", "f1"])
def test_otros_criterios(criterion):
    y = np.array([1, 1, 0, 0])
    s = np.array([0.8, 0.7, 0.3, 0.2])
    choice = to.select_threshold(to.sweep(y, s, 0.05), criterion)
    assert 0.3 < choice["threshold"] <= 0.7


def test_umbral_requiere_ambas_clases_y_paso_valido():
    with pytest.raises(ValueError):
        to.sweep(np.array([1, 1]), np.array([0.2, 0.3]))
    with pytest.raises(ValueError):
        to.threshold_grid(0)
    with pytest.raises(ValueError):
        to.select_threshold([], "magia")


def test_umbral_nunca_con_test():
    with pytest.raises(ev.EvaluationError, match="validación"):
        ot.optimize(split="test")


def test_comparacion_inicial_vs_elegido():
    comp = to.compare(Y, S, 0.85)
    assert comp["initial"]["threshold"] == 0.5 and comp["selected"]["threshold"] == 0.85
    assert comp["selected"]["defects_approved"] == 0


# --- Análisis de errores -------------------------------------------------------------

PREDS = [
    {"image_id": "a", "cap_id": "tapa_0001", "relative_path": "buenas/a.png", "label": 1, "score": 0.9},
    {"image_id": "b", "cap_id": "tapa_0002", "relative_path": "buenas/b.png", "label": 1, "score": 0.05},
    {"image_id": "c", "cap_id": "tapa_0003", "relative_path": "malas/c.png", "label": 0, "score": 0.55},
    {"image_id": "d", "cap_id": "tapa_0004", "relative_path": "malas/d.png", "label": 0, "score": 0.1},
]


def test_tipos_de_error():
    rows = ea.classify_rows(PREDS, 0.5, {"c": "grieta", "d": "perforacion"})
    assert [r["error_type"] for r in rows] == [ea.OK, ea.FALSE_NEGATIVE, ea.FALSE_POSITIVE, ea.OK]
    assert rows[2]["near_threshold"] and not rows[0]["near_threshold"]
    assert rows[1]["review_label"]                                   # error muy seguro -> revisar etiqueta
    s = ea.summarize(rows)
    assert (s["defects_approved"], s["goods_rejected"], s["correct"]) == (1, 1, 2)
    assert s["hardest_defect_types"] == ["grieta"]
    assert s["by_defect_type"]["grieta"]["tasa_aprobacion"] == 1.0


def test_csv_de_errores(tmp_path):
    path = ea.write_csv(ea.classify_rows(PREDS, 0.5), tmp_path / "errores.csv")
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    for col in ("image_id", "cap_id", "relative_path", "true_label", "predicted_label", "model_score",
                "decision_threshold", "correct", "error_type", "defect_type"):
        assert col in header


def test_galeria(tmp_path, write_image):
    for p in PREDS:
        write_image(tmp_path / p["relative_path"])
    gallery = ea.make_gallery(ea.classify_rows(PREDS, 0.5), tmp_path, tmp_path / "g.png")
    assert gallery is not None and gallery.stat().st_size > 0
    assert ea.make_gallery(ea.classify_rows(PREDS[:1], 0.5), tmp_path, tmp_path / "h.png") is None


# --- Promoción ----------------------------------------------------------------------

def test_criterios_de_promocion():
    good = {"defect_approval_rate": 0.0, "recall": 0.95}
    assert ev.promotion_status(good, {"buenas": 25, "malas": 30}) == ("aprobado_prototipo", [])
    status, reasons = ev.promotion_status(good, {"buenas": 3, "malas": 3})
    assert status == "experimental" and len(reasons) == 2
    status, _ = ev.promotion_status({"defect_approval_rate": 0.2, "recall": 0.95}, {"buenas": 25, "malas": 25})
    assert status == "experimental"


# --- Cadena completa con un experimento real corto ------------------------------------

@pytest.fixture(scope="module")
def run_env(phase6_dataset, tmp_path_factory):
    experiments = tmp_path_factory.mktemp("exp_eval")
    r = train.train_model(epochs=4, batch_size=8, splits_dir=phase6_dataset / "splits", dataset_dir=phase6_dataset,
                          experiments_dir=experiments, check_dataset=False, tensorboard=False, verbose=False)
    assert r["status"] == em.STATUS_COMPLETED
    return {"experiments": experiments, "splits_dir": phase6_dataset / "splits", "dataset_dir": phase6_dataset,
            "run_id": r["run_id"], "models": tmp_path_factory.mktemp("models")}


def kw(env):
    return {"experiments_dir": env["experiments"], "splits_dir": env["splits_dir"], "dataset_dir": env["dataset_dir"]}


def test_cadena_validacion_umbral_test_y_promocion(run_env):
    exp = em.Experiment(run_env["experiments"] / run_env["run_id"])

    val = ev.evaluate_run("validation", **kw(run_env))
    assert val["split"] == "validation" and val["threshold"] == config.DECISION_THRESHOLD
    for name in ("predictions_validation.csv", "errors_validation.csv", "metrics_validation.json",
                 "confusion_validation.png", "confusion_validation_norm.png", "classification_report_validation.txt"):
        assert (exp.evaluation_dir / name).is_file(), name

    with pytest.raises(ev.EvaluationError, match="umbral congelado"):
        ev.evaluate_run("test", **kw(run_env))                  # test exige umbral congelado
    with pytest.raises(ev.EvaluationError, match="No se acepta --threshold"):
        ev.evaluate_run("test", threshold=0.3, **kw(run_env))

    thr = ot.optimize(**kw(run_env))
    assert thr["split"] == "validation" and thr["frozen"]
    assert (exp.evaluation_dir / "threshold_sweep.png").is_file()
    assert set(thr["comparison"]) == {"initial", "selected"}

    test = ev.evaluate_run("test", **kw(run_env))
    assert test["threshold"] == thr["selected_threshold"] and test["independent"] is True
    assert len(exp.load_config()["test_evaluations"]) == 1

    with pytest.raises(ev.EvaluationError, match="ya fue evaluado"):
        ev.evaluate_run("test", **kw(run_env))
    with pytest.raises(ev.EvaluationError, match="congelado"):
        ot.optimize(**kw(run_env))                              # no se re-ajusta tras ver test
    again = ev.evaluate_run("test", force_retest=True, **kw(run_env))
    assert again["independent"] is False and "independiente" in again["warning"]

    promo = ev.promote_model(experiments_dir=run_env["experiments"], models_dir=run_env["models"])
    assert promo["status"] == "experimental"                    # pocas tapas en test
    for name in ("modelo_taparroscas.keras", "metadata.json", "class_mapping.json", "evaluation_summary.json"):
        assert (run_env["models"] / name).is_file()
    meta = json.loads((run_env["models"] / "metadata.json").read_text(encoding="utf-8"))
    assert meta["experiment_id"] == run_env["run_id"] and meta["model_status"] == "experimental"
    assert meta["decision_threshold"] == thr["selected_threshold"]
    assert meta["known_limitations"] and meta["test_metrics"] and meta["validation_metrics"]

    second = ev.promote_model(experiments_dir=run_env["experiments"], models_dir=run_env["models"])
    assert second["previous_version"] is not None                # se conserva la versión anterior
    assert (run_env["models"] / "versions" / run_env["run_id"] / "modelo_taparroscas.keras").is_file()

    text, info = gr.build_report(exp)
    assert "## Métricas – test" in text and (exp.path / "report.md").is_file()
    rows, path = gr.write_comparison(run_env["experiments"])
    assert rows[0]["test_evaluated"] is True and path.is_file()


def test_manifiesto_modificado_impide_evaluar(run_env, tmp_path):
    exp = em.Experiment(run_env["experiments"] / run_env["run_id"])
    cfg = exp.load_config()
    original = cfg["manifest_sha256"]["validation"]
    exp.update(manifest_sha256={**cfg["manifest_sha256"], "validation": "0" * 64})
    try:
        with pytest.raises(ev.EvaluationError, match="cambiaron"):
            ev.evaluate_run("validation", **kw(run_env))
    finally:
        exp.update(manifest_sha256={**cfg["manifest_sha256"], "validation": original})


def test_split_invalido(run_env):
    with pytest.raises(ev.EvaluationError):
        ev.evaluate_run("train", **kw(run_env))
