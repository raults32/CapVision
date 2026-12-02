"""Pruebas del motor de inferencia (Fase 7).

El modelo es SINTÉTICO (score según el brillo): estas pruebas verifican la
mecánica, no la precisión real de la clasificación de taparroscas.
"""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import TEST_INPUT_SIDE, TEST_THRESHOLD, encode, gray_image
from software import config
from software import data_pipeline as dp
from software.dataset_manager import read_image
from software.model_loader import LoadedModel
from software.predict import (ImageValidationError, InferenceError, TaparroscaClassifier, validate_array,
                              validate_score)

BRIGHT, DARK = 220, 40    # brillo medio -> score ~0.97 y ~0.06 con el modelo sintético


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def classifier(inference_model):
    return TaparroscaClassifier(inference_model(), check_quality=False)


@pytest.fixture
def photo(tmp_path):
    def _photo(value, name="tapa.png", width=320, height=240):
        path = tmp_path / "fotos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode(gray_image(value, width, height), path.suffix))
        return path
    return _photo


class FakeModel:
    """Modelo falso que devuelve una salida fija (para probar la validación de la salida)."""

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def predict_on_batch(self, batch):
        self.calls += 1
        if isinstance(self.output, Exception):
            raise self.output
        return np.asarray(self.output)


def with_fake(classifier, output):
    info = classifier.load()
    fake = FakeModel(output)
    classifier._loaded = LoadedModel(fake, info)
    return fake


# -- Predicciones válidas ------------------------------------------------------

def test_imagen_clara_aprobada_true(classifier, photo):
    r = classifier.predict_image(photo(BRIGHT))
    assert r.status == config.STATUS_APPROVED and r.approved is True and r.predicted_class == 1
    assert r.class_name == "buena" and r.threshold == TEST_THRESHOLD
    assert r.score_good > TEST_THRESHOLD and r.score_bad == pytest.approx(1 - r.score_good)
    assert r.model_version == "run_prueba_sintetica" and (r.image_width, r.image_height) == (320, 240)
    assert r.inference_time_ms > 0 and r.preprocessing_time_ms > 0
    assert r.total_processing_time_ms >= r.inference_time_ms + r.preprocessing_time_ms


def test_imagen_oscura_no_aprobada_false(classifier, photo):
    r = classifier.predict_image(photo(DARK))
    assert r.status == config.STATUS_REJECTED and r.approved is False and r.predicted_class == 0
    assert r.class_name == "mala" and r.score_good < TEST_THRESHOLD


def test_ruta_y_matriz_dan_el_mismo_score(classifier, photo):
    path = photo(BRIGHT)
    assert classifier.predict_image(path).score_good == pytest.approx(
        classifier.predict_array(read_image(path)).score_good)


def test_rutas_con_espacios_y_acentos(classifier, photo):
    r = classifier.predict_image(photo(BRIGHT, name="tapa ñ número 1.jpg"))
    assert r.is_prediction and r.image_name == "tapa ñ número 1.jpg"


# -- Preprocesamiento ----------------------------------------------------------

@pytest.mark.parametrize("size", [(320, 240), (240, 320), (100, 100)])
def test_preprocesamiento_identico_al_entrenamiento(classifier, photo, size):
    """La entrada de la inferencia es exactamente la del pipeline de entrenamiento."""
    path = photo(BRIGHT, width=size[0], height=size[1])
    batch = classifier.prepare_input(read_image(path))
    trained = dp.load_image(path, "", (TEST_INPUT_SIDE, TEST_INPUT_SIDE), "pad").astype(np.float32)
    assert batch.shape == (1, TEST_INPUT_SIDE, TEST_INPUT_SIDE, 3) and batch.dtype == np.float32
    np.testing.assert_array_equal(batch[0], trained)


def test_conversion_bgr_a_rgb(classifier):
    blue_bgr = np.zeros((64, 64, 3), np.uint8)
    blue_bgr[:, :, 0] = 255
    batch = classifier.prepare_input(blue_bgr)
    assert batch[0, :, :, 2].min() == 255 and batch[0, :, :, 0].max() == 0


def test_normalizacion_una_sola_vez(classifier):
    """La entrada llega en [0, 255]; solo la capa Rescaling divide entre 255."""
    white = np.full((64, 64, 3), 255, np.uint8)
    batch = classifier.prepare_input(white)
    assert batch.max() == 255.0
    # Con Rescaling una vez: sigmoid(10*1 - 5) = 0.9933. Si se normalizara dos veces: sigmoid(-4.96) ≈ 0.007.
    assert classifier.predict_array(white).score_good == pytest.approx(1 / (1 + np.exp(-5)), abs=1e-4)


def test_gris_y_transparencia(classifier):
    gray = np.full((64, 64), BRIGHT, np.uint8)
    assert classifier.predict_array(gray).approved
    bgra = np.dstack([np.full((64, 64, 3), BRIGHT, np.uint8), np.full((64, 64), 100, np.uint8)])
    r = classifier.predict_array(bgra)
    assert r.is_prediction and any("transparencia" in w for w in r.warnings)


def test_entrada_no_se_modifica(classifier):
    image = gray_image(BRIGHT)
    copy = image.copy()
    classifier.predict_array(image)
    np.testing.assert_array_equal(image, copy)


# -- Validación de imágenes ----------------------------------------------------

@pytest.mark.parametrize("name,content,match", [
    ("nota.txt", b"hola", "Formato no compatible"),
    ("dañada.jpg", b"no es una imagen", "decodificar"),
    ("vacia.png", b"", "vacío"),
])
def test_archivos_invalidos(classifier, tmp_path, name, content, match):
    path = tmp_path / name
    path.write_bytes(content)
    r = classifier.predict_image(path)
    assert r.status == config.STATUS_INVALID_IMAGE and match in r.error_message
    assert r.approved is False and r.score_good is None and r.predicted_class is None


def test_archivo_inexistente(classifier, tmp_path):
    r = classifier.predict_image(tmp_path / "no_existe.jpg")
    assert r.status == config.STATUS_INVALID_IMAGE and "No existe" in r.error_message


@pytest.mark.parametrize("array,match", [
    (None, "None"),
    (np.zeros((0, 0, 3), np.uint8), "vacía"),
    (np.full((64, 64, 3), np.nan, np.float32), "NaN"),
    (np.zeros((64, 64, 3), np.float32), "uint8"),
    (np.zeros((64, 64, 2), np.uint8), "Canales"),
    (np.zeros((10, 10, 3), np.uint8), "Resolución insuficiente"),
])
def test_matrices_invalidas(classifier, array, match):
    r = classifier.predict_array(array)
    assert r.status == config.STATUS_INVALID_IMAGE and match in r.error_message


def test_resolucion_minima_e_imagen_uniforme(inference_model):
    clf = TaparroscaClassifier(inference_model(), check_quality=False)
    r = clf.predict_array(np.full((40, 40, 3), BRIGHT, np.uint8)[:, :24])   # 24 px < 32 de la red
    assert r.status == config.STATUS_INVALID_IMAGE   # 24 < INFERENCE_MIN_SIDE (32)
    small = validate_array(np.full((33, 33, 3), 9, np.uint8))[1]
    assert any("uniforme" in w for w in small)


def test_advertencia_de_calidad_no_es_defecto(inference_model):
    clf = TaparroscaClassifier(inference_model(), check_quality=True)
    r = clf.predict_array(np.full((240, 320, 3), 250, np.uint8))
    assert r.status == config.STATUS_APPROVED          # la advertencia no cambia la decisión
    assert any("sobreexpuesta" in w for w in r.warnings)


# -- Modelo no disponible ------------------------------------------------------

def test_modelo_inexistente_no_clasifica(tmp_path, photo):
    r = TaparroscaClassifier(tmp_path / "modelo_taparroscas.keras").predict_image(photo(BRIGHT))
    assert r.status == config.STATUS_MODEL_UNAVAILABLE and r.approved is False and r.score_good is None


def test_modelo_no_entrenado_no_clasifica(inference_model, photo):
    path = inference_model(trained=False, states=["construido"])
    assert TaparroscaClassifier(path).predict_image(photo(BRIGHT)).status == config.STATUS_MODEL_UNAVAILABLE
    # Ni siquiera en modo técnico se entregan clasificaciones.
    r = TaparroscaClassifier(path, allow_untrained=True).predict_image(photo(BRIGHT))
    assert r.status == config.STATUS_MODEL_UNAVAILABLE and r.score_good is None


# -- Salida de la red ----------------------------------------------------------

@pytest.mark.parametrize("output,match", [
    ([[np.nan]], "finita"), ([[np.inf]], "finita"), ([[1.5]], "fuera de"), ([[-0.1]], "fuera de"),
    ([[0.2, 0.8]], "Forma"), ("texto", "numérica"),
])
def test_validate_score_rechaza_salidas_invalidas(output, match):
    with pytest.raises(InferenceError, match=match):
        validate_score(output)


def test_salida_nan_es_error_de_inferencia(classifier):
    with_fake(classifier, [[np.nan]])
    r = classifier.predict_array(gray_image(BRIGHT))
    assert r.status == config.STATUS_INFERENCE_ERROR and r.approved is False and r.score_good is None


def test_excepcion_del_modelo_es_error_de_inferencia(classifier):
    with_fake(classifier, MemoryError())
    r = classifier.predict_array(gray_image(BRIGHT))
    assert r.status == config.STATUS_INFERENCE_ERROR and "memoria" in r.error_message


def test_score_igual_al_umbral_se_aprueba(classifier):
    with_fake(classifier, [[TEST_THRESHOLD]])
    assert classifier.predict_array(gray_image(BRIGHT)).approved is True


def test_zona_de_revision(inference_model):
    clf = TaparroscaClassifier(inference_model(), review_margin=0.05, check_quality=False)
    with_fake(clf, [[TEST_THRESHOLD + 0.01]])
    r = clf.predict_array(gray_image(BRIGHT))
    assert r.status == config.STATUS_REVIEW and r.approved is False


def test_margen_invalido():
    with pytest.raises(ValueError):
        TaparroscaClassifier(review_margin=0.7)


# -- Reutilización y no modificación ---------------------------------------------

def test_modelo_se_carga_una_vez_y_no_cambian_los_pesos(inference_model, photo, monkeypatch):
    import keras

    path = inference_model()
    calls = []
    original = keras.models.load_model
    monkeypatch.setattr(keras.models, "load_model", lambda *a, **k: calls.append(1) or original(*a, **k))
    clf = TaparroscaClassifier(path, check_quality=False)
    clf.load()
    before = [w.copy() for w in clf._loaded.model.get_weights()]
    for value in (BRIGHT, DARK, BRIGHT):
        clf.predict_image(photo(value, name=f"t{value}.png"))
    TaparroscaClassifier(path).predict_image(photo(BRIGHT))      # otra instancia: misma caché
    assert len(calls) == 1
    for a, b in zip(before, clf._loaded.model.get_weights()):
        np.testing.assert_array_equal(a, b)


def test_archivo_original_no_se_modifica(classifier, photo):
    path = photo(BRIGHT)
    digest = sha(path)
    classifier.predict_image(path)
    assert sha(path) == digest


def test_importar_no_carga_tensorflow_ni_el_modelo():
    code = "import sys, software.predict, software.model_loader; print('tensorflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=config.PROJECT_ROOT)
    assert out.stdout.strip() == "False", out.stderr


def test_info_del_modelo(classifier):
    info = classifier.info()
    assert info["input_size"] == [TEST_INPUT_SIDE, TEST_INPUT_SIDE] and info["review_margin_in_use"] is None
    json.dumps(info)   # serializable


# -- Benchmark ------------------------------------------------------------------

def test_benchmark_mide_tiempos_reales(inference_model, photo):
    from scripts.benchmark_inference import run_benchmark

    r = run_benchmark(inference_model(), photo(BRIGHT), repetitions=3, warmup=1)
    assert r["repetitions"] == 3 and r["model_load_ms"] > 0 and r["first_inference_ms"] > 0
    for key in ("decode_ms", "preprocessing_ms", "inference_ms", "total_per_image_ms"):
        s = r[key]
        assert s["min_ms"] <= s["median_ms"] <= s["max_ms"] and s["min_ms"] > 0
    assert r["input_resolution"] == f"{TEST_INPUT_SIDE}x{TEST_INPUT_SIDE}x3"
    with pytest.raises(ValueError):
        run_benchmark(inference_model(), None, repetitions=1)


def test_validacion_de_imagen_lanza_error_tipado(tmp_path):
    from software.predict import read_image_file
    with pytest.raises(ImageValidationError):
        read_image_file(tmp_path)          # una carpeta no es un archivo
