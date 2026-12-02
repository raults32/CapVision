"""Pruebas de la arquitectura de la CNN (software/model.py) y de predict.py.

No requieren GPU, cámara ni dataset real: usan tensores sintéticos.
"""

import json

import keras
import numpy as np
import pytest

from software import config
from software import model as cnn
from software.predict import interpret_probability


@pytest.fixture(scope="module")
def compiled():
    keras.utils.set_random_seed(config.RANDOM_SEED)
    return cnn.create_model()


def random_batch(n=4, shape=(128, 128, 3), seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, *shape)).astype(np.float32)


# --- Construcción -----------------------------------------------------------

def test_dimensiones_de_entrada_y_salida(compiled):
    assert compiled.input_shape == (None, 128, 128, 3)
    assert compiled.output_shape == (None, 1)
    assert cnn.default_input_shape() == (config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 3) == (128, 128, 3)


def test_parametros_coinciden_con_el_calculo_teorico(compiled):
    params = cnn.count_params(compiled)
    assert params == {"trainable": 101_569, "non_trainable": 0, "total": 101_569}
    assert cnn.expected_param_count() == 101_569


def test_orden_de_capas_y_activaciones(compiled):
    layers = [(type(l).__name__, l.get_config().get("activation")) for l in compiled.layers[1:]]
    assert layers == [
        ("Rescaling", None),
        ("Conv2D", "relu"), ("MaxPooling2D", None),
        ("Conv2D", "relu"), ("MaxPooling2D", None),
        ("Conv2D", "relu"), ("MaxPooling2D", None),
        ("GlobalAveragePooling2D", None),
        ("Dense", "relu"), ("Dropout", None), ("Dense", "sigmoid"),
    ]
    assert [compiled.get_layer(f"conv{i}").filters for i in (1, 2, 3)] == [32, 64, 128]
    assert compiled.get_layer("normalizacion").scale == pytest.approx(1 / 255)
    assert compiled.get_layer("dropout").rate == pytest.approx(0.3)
    assert compiled.get_layer("densa").units == 64


def test_sin_pesos_preentrenados(compiled):
    # Todos los pesos son entrenables y vienen de una inicialización aleatoria.
    assert all(w.trainable for w in compiled.weights)
    assert not any(isinstance(l, keras.Model) for l in compiled.layers)


def test_resolucion_configurable():
    m = cnn.build_model((64, 96, 3))
    assert m.output_shape == (None, 1)
    assert cnn.count_params(m)["total"] == 101_569   # GAP hace el conteo independiente de la resolución


@pytest.mark.parametrize("shape", [(128, 128), (128, 128, 1), (0, 128, 3), (4, 4, 3)])
def test_formas_invalidas(shape):
    with pytest.raises(ValueError):
        cnn.build_model(shape)


def test_dropout_invalido():
    with pytest.raises(ValueError):
        cnn.build_model(dropout_rate=1.0)


# --- Compilación --------------------------------------------------------------

def test_compilacion(compiled):
    assert isinstance(compiled.optimizer, keras.optimizers.Adam)
    assert float(compiled.optimizer.learning_rate) == pytest.approx(0.001)
    assert isinstance(compiled.loss, keras.losses.BinaryCrossentropy)
    names = [m.name for m in cnn.build_metrics()]
    assert tuple(names) == cnn.METRIC_NAMES


def test_metricas_toman_buenas_como_positiva():
    """FP = mala (0) aprobada; FN = buena (1) rechazada."""
    y_true = np.array([[1], [1], [0], [0]], dtype=np.float32)
    y_pred = np.array([[0.9], [0.2], [0.8], [0.1]], dtype=np.float32)
    results = {}
    for metric in cnn.build_metrics():
        metric.update_state(y_true, y_pred)
        results[metric.name] = float(metric.result())
    assert (results["tp"], results["fn"], results["fp"], results["tn"]) == (1, 1, 1, 1)
    assert results["precision"] == pytest.approx(0.5)
    assert results["recall"] == pytest.approx(0.5)


# --- Propagación hacia adelante y hacia atrás ------------------------------------

def test_forward_sigmoide_finita(compiled):
    check = cnn.check_prediction(compiled, random_batch())
    probs = np.array(check["probabilities"])
    assert probs.shape == (4,)
    assert np.all(np.isfinite(probs)) and probs.min() >= 0 and probs.max() <= 1
    assert check["valid_classification"] is False
    for p, label, name in zip(probs, check["labels"], check["classes"]):
        assert label == int(p >= config.DECISION_THRESHOLD)
        assert name == config.LABEL_TO_CLASS[label]


def test_forward_con_entrada_de_forma_incorrecta(compiled):
    with pytest.raises(cnn.PredictionCheckError):
        cnn.check_prediction(compiled, random_batch(shape=(64, 64, 3)))


def test_backward_actualiza_pesos_sin_nan():
    keras.utils.set_random_seed(1)
    m = cnn.create_model()
    x = random_batch(8, seed=1)
    y = np.array([[i % 2] for i in range(8)], dtype=np.float32)
    before = [w.copy() for w in m.get_weights()]
    logs = m.train_on_batch(x, y, return_dict=True)
    after = m.get_weights()
    assert all(np.isfinite(v) for v in logs.values())
    assert all(np.all(np.isfinite(w)) for w in after)
    assert sum(not np.array_equal(a, b) for a, b in zip(before, after)) == len(after)


# --- Guardado, carga y metadatos ---------------------------------------------------

def test_guardar_y_cargar_modelo_de_prueba(compiled, tmp_path):
    path = cnn.save_model(compiled, tmp_path / "untrained_test.keras", trained=False)
    reloaded = cnn.load_model(path)
    x = random_batch(2)
    np.testing.assert_allclose(compiled.predict(x, verbose=0), reloaded.predict(x, verbose=0), atol=1e-6)


def test_modelo_sin_entrenar_no_usa_el_nombre_final(compiled, tmp_path):
    with pytest.raises(ValueError):
        cnn.save_model(compiled, config.MODEL_PATH, trained=False)
    with pytest.raises(ValueError):
        cnn.save_model(compiled, tmp_path / "modelo.h5", trained=True)
    assert config.MODEL_PATH.suffix == ".keras"


def test_cargar_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        cnn.load_model(tmp_path / "no_existe.keras")


def test_metadatos(compiled, tmp_path):
    meta = cnn.build_metadata(compiled, [cnn.STATE_BUILT, cnn.STATE_COMPILED, cnn.STATE_TECH_TESTED])
    assert meta["input"] == {"height": 128, "width": 128, "channels": 3, "color_order": "RGB"}
    assert meta["class_mapping"] == {"buenas": 1, "malas": 0}
    assert meta["output_activation"] == "sigmoid"
    assert meta["trained"] is False and meta["validated"] is False
    assert meta["decision_threshold"] == config.DECISION_THRESHOLD
    assert meta["production_format"] == ".keras"
    assert "Rescaling" in meta["normalization"]
    path = cnn.write_metadata(meta, tmp_path / "metadata.json")
    assert json.loads(path.read_text(encoding="utf-8"))["model_name"] == config.MODEL_NAME
    with pytest.raises(ValueError):
        cnn.build_metadata(compiled, ["inventado"])


# --- Interpretación de la salida -----------------------------------------------------

@pytest.mark.parametrize("p, label, name", [(0.5, 1, "buenas"), (0.97, 1, "buenas"), (0.49, 0, "malas"), (0.0, 0, "malas")])
def test_interpretar_probabilidad(p, label, name):
    r = interpret_probability(p, 0.5)
    assert (r["label"], r["class"], r["approved"]) == (label, name, label == 1)
    assert r["confidence"] == pytest.approx(p if label else 1 - p)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf")])
def test_probabilidad_invalida(p):
    with pytest.raises(ValueError):
        interpret_probability(p)
