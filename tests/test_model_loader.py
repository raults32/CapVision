"""Pruebas de la carga y verificación del modelo (Fase 7). Usa un modelo SINTÉTICO."""

import json

import pytest

from conftest import TEST_INPUT_SIDE, TEST_THRESHOLD, build_brightness_model, inference_metadata
from software import model_loader as ml


def test_carga_modelo_valido(inference_model):
    path = inference_model()
    info = ml.ModelLoader(path).load().info
    assert info.input_size == (TEST_INPUT_SIDE, TEST_INPUT_SIDE)   # del modelo, no de config (128)
    assert info.threshold == TEST_THRESHOLD
    assert info.class_mapping == {"buenas": 1, "malas": 0}
    assert info.model_version == "run_prueba_sintetica"
    assert info.trained and info.load_time_ms > 0 and len(info.file_sha256) == 64


def test_modelo_inexistente(tmp_path):
    with pytest.raises(ml.ModelNotFoundError, match="No existe el modelo"):
        ml.ModelLoader(tmp_path / "modelo_taparroscas.keras").load()


def test_metadatos_inexistentes(inference_model):
    path = inference_model()
    (path.parent / "metadata.json").unlink()
    with pytest.raises(ml.ModelNotFoundError, match="metadatos"):
        ml.ModelLoader(path).load()


def test_modelo_no_entrenado_se_rechaza(inference_model):
    path = inference_model(trained=False, states=["construido", "compilado", "probado_tecnicamente"])
    with pytest.raises(ml.ModelNotTrainedError):
        ml.ModelLoader(path).load()


def test_metadatos_de_la_fase5_se_rechazan(inference_model, tmp_path):
    """El metadata.json actual del proyecto (sin entrenar) nunca habilita la clasificación."""
    path = inference_model(companions=False)
    phase5 = inference_metadata(trained=False, states=["construido", "compilado", "probado_tecnicamente"],
                                model_file=None, threshold_status="provisional")
    (path.parent / "metadata.json").write_text(json.dumps(phase5), encoding="utf-8")
    with pytest.raises(ml.ModelNotTrainedError):
        ml.ModelLoader(path).load()


@pytest.mark.parametrize("overrides,match", [
    ({"class_mapping": {"buenas": 0, "malas": 1}}, "Mapeo"),
    ({"decision_threshold": 1.5}, "Umbral inválido"),
    ({"decision_threshold": None}, "Umbral inválido"),
    ({"model_file": "otro.keras"}, "describen"),
    ({"preprocessing": {"aspect_strategy": "estirar"}}, "aspecto"),
    ({"input": {"height": 128, "width": 128, "channels": 3}}, "entrada"),
    ({"review_margin": 0.9}, "review_margin"),
])
def test_metadatos_incompatibles(inference_model, overrides, match):
    path = inference_model(companions=False, **overrides)
    with pytest.raises(ml.IncompatibleModelError, match=match):
        ml.ModelLoader(path).load()


def test_umbral_contradictorio_entre_archivos(inference_model):
    path = inference_model()
    (path.parent / "class_mapping.json").write_text(
        json.dumps({"class_mapping": {"buenas": 1, "malas": 0}, "threshold": 0.5}), encoding="utf-8")
    with pytest.raises(ml.IncompatibleModelError, match="contradictorio"):
        ml.ModelLoader(path).load()


def test_metadatos_json_danados(inference_model):
    path = inference_model()
    (path.parent / "metadata.json").write_text("{no es json", encoding="utf-8")
    with pytest.raises(ml.IncompatibleModelError, match="JSON"):
        ml.ModelLoader(path).load()


def test_modelo_corrupto(inference_model):
    path = inference_model()
    path.write_bytes(b"esto no es un archivo keras")
    with pytest.raises(ml.CorruptModelError):
        ml.ModelLoader(path).load()


def test_formato_no_keras(inference_model):
    path = inference_model()
    other = path.with_suffix(".h5")
    path.rename(other)
    with pytest.raises(ml.IncompatibleModelError, match=".keras"):
        ml.ModelLoader(other).load()


def test_modelo_sin_rescaling_es_incompatible(inference_model):
    path = inference_model()
    build_brightness_model(rescaling=False).save(path)
    with pytest.raises(ml.IncompatibleModelError, match="Rescaling"):
        ml.ModelLoader(path).load()


def test_cache_evita_cargas_repetidas(inference_model, monkeypatch):
    import keras

    path = inference_model()
    calls = []
    original = keras.models.load_model
    monkeypatch.setattr(keras.models, "load_model", lambda *a, **k: calls.append(k) or original(*a, **k))
    a = ml.ModelLoader(path).load()
    b = ml.ModelLoader(path).load()
    assert a.model is b.model and len(calls) == 1
    assert calls[0].get("compile") is False


def test_modo_tecnico_sin_entrenar_advierte(inference_model):
    path = inference_model(trained=False, states=["construido"])
    info = ml.ModelLoader(path, allow_untrained=True).load().info
    assert not info.trained and any("SIN ENTRENAR" in w for w in info.warnings)


def test_umbral_provisional_advierte(inference_model):
    path = inference_model(companions=False, experiment_id=None, threshold_status="provisional")
    info = ml.ModelLoader(path).load().info
    assert any("umbral" in w.lower() for w in info.warnings)
