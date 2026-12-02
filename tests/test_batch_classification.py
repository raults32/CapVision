"""Pruebas de la clasificación por lotes, la línea de comandos y la visualización (Fase 7).

El modelo es SINTÉTICO: se verifica la mecánica, no la precisión.
"""

import hashlib
import json

import numpy as np
import pytest

from conftest import encode, gray_image
from scripts import classify_folder as cf
from scripts import classify_image as ci
from software import config
from software.predict import TaparroscaClassifier
from software.prediction_logger import PredictionLogger
from software.prediction_result import error_result, prediction_result
from software.result_overlay import draw_result, status_color

BRIGHT, DARK = 220, 40


@pytest.fixture
def folder(tmp_path):
    """Carpeta con 2 claras, 2 oscuras, 1 JPG dañado, 1 TXT y una subcarpeta."""
    src = tmp_path / "Fotos de prueba"
    src.mkdir()
    for i, value in enumerate((BRIGHT, BRIGHT, DARK, DARK)):
        (src / f"tapa_{i}.png").write_bytes(encode(gray_image(value + i), ".png"))
    (src / "dañada.jpg").write_bytes(b"no es una imagen")
    (src / "notas.txt").write_text("no es imagen")
    (src / "sub").mkdir()
    (src / "sub" / "tapa_sub.png").write_bytes(encode(gray_image(BRIGHT), ".png"))
    return src


def snapshot(src):
    return {p.relative_to(src): hashlib.sha256(p.read_bytes()).hexdigest() for p in src.rglob("*") if p.is_file()}


def test_lote_cuenta_decisiones_sin_exactitud(folder, inference_model):
    clf = TaparroscaClassifier(inference_model(), check_quality=False)
    results, summary = cf.classify_folder(folder, clf)
    assert len(results) == 5
    assert (summary["approved"], summary["rejected"], summary["invalid_images"]) == (2, 2, 1)
    assert summary["skipped_non_image_files"] == 1
    assert "accuracy" not in summary and "no una medida de exactitud" in summary["note"]


def test_lote_recursivo(folder, inference_model):
    clf = TaparroscaClassifier(inference_model(), check_quality=False)
    results, _ = cf.classify_folder(folder, clf, recursive=True)
    assert len(results) == 6


def test_lote_no_modifica_originales(folder, inference_model, tmp_path):
    before = snapshot(folder)
    clf = TaparroscaClassifier(inference_model(), check_quality=False)
    cf.classify_folder(folder, clf, recursive=True, logger=PredictionLogger(directory=tmp_path / "log"))
    assert snapshot(folder) == before


def test_lote_carga_el_modelo_una_vez(folder, inference_model, monkeypatch):
    import keras

    calls = []
    original = keras.models.load_model
    monkeypatch.setattr(keras.models, "load_model", lambda *a, **k: calls.append(1) or original(*a, **k))
    cf.classify_folder(folder, TaparroscaClassifier(inference_model(), check_quality=False))
    assert len(calls) == 1


def test_lote_sin_modelo_se_detiene(folder, tmp_path):
    results, summary = cf.classify_folder(folder, TaparroscaClassifier(tmp_path / "no.keras"))
    assert len(results) == 1 and summary["model_unavailable"] == 1


def test_cli_lote_exporta(folder, inference_model, tmp_path, capsys):
    out = tmp_path / "salida"
    code = cf.main(["--source", str(folder), "--model", str(inference_model()), "--output-dir", str(out), "--no-log"])
    assert code == 0
    assert (out / "results.csv").is_file()
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["summary"]["approved"] == 2 and len(data["results"]) == 5
    assert "RESUMEN DEL LOTE" in capsys.readouterr().out


def test_cli_imagen_json_con_espacios(inference_model, tmp_path, capsys):
    path = tmp_path / "mis fotos" / "tapa ñ 01.png"
    path.parent.mkdir()
    path.write_bytes(encode(gray_image(BRIGHT), ".png"))
    code = ci.main(["--image", str(path), "--model", str(inference_model()), "--json", "--no-log"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["status"] == "APROBADA" and data["approved"] is True
    assert data["image_name"] == "tapa ñ 01.png"


def test_cli_imagen_texto_y_registro(inference_model, tmp_path, capsys, monkeypatch):
    path = tmp_path / "tapa.png"
    path.write_bytes(encode(gray_image(DARK), ".png"))
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "pred")
    code = ci.main(["--image", str(path), "--model", str(inference_model())])
    out = capsys.readouterr().out
    assert code == 0 and "FALSE (no aprobada)" in out and "Score buena" in out and "Umbral" in out
    assert (tmp_path / "pred" / "predictions.csv").is_file()


def test_cli_imagen_invalida_codigo_1(inference_model, tmp_path, capsys):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"???")
    assert ci.main(["--image", str(bad), "--model", str(inference_model()), "--no-log"]) == 1
    assert "NO es un defecto confirmado" in capsys.readouterr().out


def test_cli_sin_modelo_informa_pendiente(tmp_path, capsys):
    img = tmp_path / "t.png"
    img.write_bytes(encode(gray_image(BRIGHT), ".png"))
    assert ci.main(["--image", str(img), "--model", str(tmp_path / "no.keras"), "--no-log"]) == 1
    assert "CLASIFICACIÓN REAL PENDIENTE" in capsys.readouterr().out


def test_selector_cancelado(monkeypatch, capsys):
    monkeypatch.setattr(ci, "select_image_file", lambda: None)
    assert ci.main(["--select"]) == 0
    assert "cancelada" in capsys.readouterr().out


def test_selector_solo_formatos_de_imagen():
    patterns = " ".join(p for _, p in ci.FILE_TYPES)
    assert all(ext in patterns for ext in config.IMAGE_EXTENSIONS) and "*.txt" not in patterns


# -- Visualización ------------------------------------------------------------

@pytest.mark.parametrize("result", [
    prediction_result(0.9, 0.5), prediction_result(0.1, 0.5), prediction_result(0.52, 0.5, review_margin=0.05),
    error_result(config.STATUS_INVALID_IMAGE, "dañada"),
])
def test_superposicion_en_copia_con_color_de_estado(result):
    image = gray_image(128, 400, 300)
    original = image.copy()
    canvas = draw_result(image, result)
    np.testing.assert_array_equal(image, original)              # el original no cambia
    # franja de texto añadida arriba: mismo ancho, más alto; la imagen queda intacta debajo
    assert canvas.shape[1] == image.shape[1] and canvas.shape[0] > image.shape[0]
    band = canvas.shape[0] - image.shape[0]
    np.testing.assert_array_equal(canvas[band + 20:-20, 20:-20], image[20:-20, 20:-20])
    assert tuple(int(v) for v in canvas[-1, -1]) == status_color(result.status)   # marco del borde


def test_colores_por_estado():
    assert status_color(config.STATUS_APPROVED) != status_color(config.STATUS_REJECTED)
    assert status_color(config.STATUS_MODEL_UNAVAILABLE) == config.DISPLAY_COLORS["otro"]


def test_imagen_grande_se_reduce_solo_en_la_copia():
    image = gray_image(128, 2000, 1000)
    assert draw_result(image, prediction_result(0.9, 0.5)).shape[1] == config.DISPLAY_MAX_SIDE
