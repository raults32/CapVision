"""Pruebas del resultado estructurado de la inferencia (Fase 7)."""

import json

import pytest

from software import config
from software.prediction_result import PredictionResult, error_result, prediction_result


def test_score_alto_es_buena_aprobada():
    r = prediction_result(0.9, 0.7)
    assert (r.predicted_class, r.class_name, r.approved, r.status) == (1, "buena", True, config.STATUS_APPROVED)
    assert r.score_bad == pytest.approx(0.1)


def test_score_bajo_es_mala_no_aprobada():
    r = prediction_result(0.3, 0.7)
    assert (r.predicted_class, r.class_name, r.approved, r.status) == (0, "mala", False, config.STATUS_REJECTED)


@pytest.mark.parametrize("score,expected", [(0.7, True), (0.6999999, False), (0.7000001, True)])
def test_limite_del_umbral(score, expected):
    """approved = score >= umbral: el valor exacto del umbral se aprueba."""
    assert prediction_result(score, 0.7).approved is expected


def test_zona_de_revision_no_aprueba_y_conserva_la_clase():
    r = prediction_result(0.72, 0.7, review_margin=0.05)
    assert r.status == config.STATUS_REVIEW and r.approved is False and r.predicted_class == 1
    assert prediction_result(0.80, 0.7, review_margin=0.05).status == config.STATUS_APPROVED


def test_sin_margen_no_hay_revision():
    assert prediction_result(0.7001, 0.7).status == config.STATUS_APPROVED


def test_error_operativo_no_inventa_clasificacion():
    r = error_result(config.STATUS_INVALID_IMAGE, "imagen dañada", image_path="C:/x/tapa 1.jpg")
    assert r.approved is False and r.is_operational_error and not r.is_prediction
    assert r.predicted_class is None and r.score_good is None and r.threshold is None
    assert r.image_name == "tapa 1.jpg"


def test_estados_invalidos_se_rechazan():
    with pytest.raises(ValueError):
        PredictionResult(status="QUIZA")
    with pytest.raises(ValueError):
        PredictionResult(status=config.STATUS_REVIEW, approved=True)
    with pytest.raises(ValueError):
        error_result(config.STATUS_APPROVED, "no es error")


def test_serializacion_json_conserva_null():
    r = error_result(config.STATUS_MODEL_UNAVAILABLE, "sin modelo")
    data = json.loads(r.to_json())
    assert data["score_good"] is None and data["inference_time_ms"] is None and data["approved"] is False
    assert PredictionResult.from_dict(data) == r


def test_ids_unicos():
    assert prediction_result(0.9, 0.5).prediction_id != prediction_result(0.9, 0.5).prediction_id
