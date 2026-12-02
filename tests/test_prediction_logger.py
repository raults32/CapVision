"""Pruebas del historial de predicciones operativas (Fase 7)."""

import csv
import json

import pytest

from software import config
from software.prediction_logger import (LOG_FIELDS, RECORD_TYPE, PredictionLogError, PredictionLogger,
                                        write_results_csv, write_results_json)
from software.prediction_result import error_result, prediction_result


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sample_results():
    ok = prediction_result(0.91, 0.7, image_path="C:/Fotos/tapa ñ 1.jpg", model_version="run_x",
                           inference_time_ms=6.5, warnings=["Imagen posiblemente desenfocada"])
    bad = error_result(config.STATUS_INVALID_IMAGE, "No se pudo decodificar", image_path="C:/Fotos/dañada.jpg")
    return ok, bad


def test_registra_csv_y_jsonl(tmp_path):
    logger = PredictionLogger(directory=tmp_path / "predictions")
    ok, bad = sample_results()
    assert logger.log(ok) and logger.log(bad)
    rows = read_csv(logger.csv_path)
    assert list(rows[0].keys()) == list(LOG_FIELDS)
    assert rows[0]["record_type"] == RECORD_TYPE and rows[0]["status"] == "APROBADA"
    assert rows[0]["image_name"] == "tapa ñ 1.jpg" and rows[0]["approved"] == "True"
    assert rows[1]["score_good"] == "" and rows[1]["error_message"] == "No se pudo decodificar"
    records = logger.read_jsonl()
    assert [r["prediction_id"] for r in records] == [ok.prediction_id, bad.prediction_id]
    assert records[1]["score_good"] is None and records[0]["warnings"] == ["Imagen posiblemente desenfocada"]


def test_no_duplica_registros(tmp_path):
    folder = tmp_path / "predictions"
    ok, _ = sample_results()
    assert PredictionLogger(directory=folder).log(ok)
    logger = PredictionLogger(directory=folder)          # nueva sesión: lee los IDs existentes
    assert logger.log(ok) is False and logger.log(ok) is False
    assert len(read_csv(logger.csv_path)) == 1 and len(logger.read_jsonl()) == 1


def test_registro_desactivable(tmp_path):
    logger = PredictionLogger(enabled=False, directory=tmp_path / "predictions")
    assert logger.log(sample_results()[0]) is False
    assert not (tmp_path / "predictions").exists()


def test_error_de_escritura_es_comprensible(tmp_path):
    blocker = tmp_path / "ocupado"
    blocker.write_text("no soy una carpeta")
    with pytest.raises(PredictionLogError, match="No se pudo escribir"):
        PredictionLogger(directory=blocker).log(sample_results()[0])


def test_no_guarda_fotografias(tmp_path):
    logger = PredictionLogger(directory=tmp_path / "predictions")
    for r in sample_results():
        logger.log(r)
    assert sorted(p.name for p in logger.directory.iterdir()) == ["predictions.csv", "predictions.jsonl"]


def test_exportacion_csv_y_json(tmp_path):
    results = list(sample_results())
    csv_path = write_results_csv(results, tmp_path / "lote" / "results.csv")
    json_path = write_results_json(results, tmp_path / "lote" / "results.json", {"images": 2})
    assert [r["status"] for r in read_csv(csv_path)] == ["APROBADA", "IMAGEN_INVALIDA"]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["record_type"] == RECORD_TYPE and data["summary"] == {"images": 2} and len(data["results"]) == 2


def test_rutas_por_defecto_separadas_de_la_evaluacion():
    assert config.PREDICTIONS_DIR == config.REPORTS_DIR / "predictions"
    assert config.EXPERIMENTS_DIR not in config.PREDICTIONS_DIR.parents
