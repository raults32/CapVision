"""Red neuronal convolucional (CNN) propia para clasificar taparroscas.

Arquitectura (versión ``config.MODEL_ARCHITECTURE_VERSION``)::

    Entrada 128x128x3 (RGB, uint8 0-255 convertido a float)
    Rescaling(1/255)                    -> valores en [0, 1] (ÚNICA normalización)
    Conv2D 32  3x3 ReLU same + MaxPool 2x2
    Conv2D 64  3x3 ReLU same + MaxPool 2x2
    Conv2D 128 3x3 ReLU same + MaxPool 2x2
    GlobalAveragePooling2D
    Dense 64 ReLU
    Dropout 0.3
    Dense 1 Sigmoid                     -> P(taparrosca buena)

Convención de clases (``config.CLASS_MAPPING``): 1 = buenas (clase positiva),
0 = malas. Por lo tanto:

- Falso positivo (FP): una tapa MALA aprobada como buena  -> error crítico.
- Falso negativo (FN): una tapa BUENA rechazada           -> desperdicio.

No se usa ningún modelo preentrenado: todos los pesos parten de una
inicialización aleatoria reproducible (``config.RANDOM_SEED``).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from software import config
from software.preprocessing import CapROI, NORMALIZED_INPUT_NAME, PREPROCESSING_VERSION, uses_normalized_input

# Estados del ciclo de vida del modelo (se registran en models/metadata.json).
STATE_BUILT = "construido"
STATE_COMPILED = "compilado"
STATE_TECH_TESTED = "probado_tecnicamente"
STATE_TRAINED = "entrenado"
STATE_VALIDATED = "validado"
MODEL_STATES = (STATE_BUILT, STATE_COMPILED, STATE_TECH_TESTED, STATE_TRAINED, STATE_VALIDATED)

METRIC_NAMES = ("accuracy", "precision", "recall", "auc", "tp", "tn", "fp", "fn")


class PredictionCheckError(RuntimeError):
    """La salida del modelo no cumple las condiciones técnicas mínimas."""


def default_input_shape() -> tuple[int, int, int]:
    """Forma de entrada configurada: ``(alto, ancho, canales)``."""
    return (config.IMAGE_HEIGHT, config.IMAGE_WIDTH, config.IMAGE_CHANNELS)


def build_model(
    input_shape: tuple[int, int, int] = (128, 128, 3),
    conv_filters: tuple[int, ...] = config.CONV_FILTERS,
    dense_units: int = config.DENSE_UNITS,
    dropout_rate: float = config.DROPOUT_RATE,
    name: str = config.MODEL_NAME,
    normalized_input: bool = False,
) -> keras.Model:
    """Construye la CNN con la API funcional de Keras (sin compilar).

    Args:
        input_shape: ``(alto, ancho, canales)``; la resolución es configurable.
        conv_filters: filtros de cada bloque Conv2D + MaxPooling.
        dense_units: neuronas de la capa densa oculta.
        dropout_rate: fracción de neuronas apagadas durante el entrenamiento.
    """
    if len(input_shape) != 3 or any(int(d) <= 0 for d in input_shape):
        raise ValueError(f"input_shape inválida {input_shape}: se espera (alto, ancho, canales) positivos.")
    if input_shape[2] != 3:
        raise ValueError("La CNN espera imágenes RGB de 3 canales.")
    if not conv_filters:
        raise ValueError("Se necesita al menos un bloque convolucional.")
    min_side = min(input_shape[0], input_shape[1])
    if min_side < 2 ** len(conv_filters):
        raise ValueError(f"La entrada {input_shape[:2]} es demasiado pequeña para {len(conv_filters)} MaxPooling 2x2.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate debe estar en [0, 1).")

    # ENTRADA: imagen de 128x128x3 (en el modelo actual: gris CLAHE + Sobel X + Sobel Y)
    input_name = NORMALIZED_INPUT_NAME if normalized_input else "imagen_rgb"
    inputs = keras.Input(shape=tuple(int(d) for d in input_shape), name=input_name)
    x = inputs if normalized_input else keras.layers.Rescaling(1.0 / 255, name="normalizacion")(inputs)
    # CAPAS CONVOLUCIONALES (parte bioinspirada: corteza visual)
    # Cada filtro de 3x3 mira solo un pedacito de la imagen (campo receptivo).
    # conv1 (32) -> bordes y estrías | conv2 (64) -> partes (aro, base) | conv3 (128) -> forma completa
    # MaxPooling 2x2 se queda con la respuesta más fuerte y reduce la imagen a la mitad.
    for i, filters in enumerate(conv_filters, start=1):
        x = keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu", name=f"conv{i}")(x)
        x = keras.layers.MaxPooling2D((2, 2), name=f"maxpool{i}")(x)
    # CLASIFICADOR: resume lo que vieron las capas y decide
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)        # un número por mapa de características
    x = keras.layers.Dense(dense_units, activation="relu", name="densa")(x)
    x = keras.layers.Dropout(dropout_rate, name="dropout")(x)
    # SALIDA: una neurona sigmoide -> probabilidad de que la tapa sea BUENA (0 a 1)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="prob_buena")(x)
    return keras.Model(inputs, outputs, name=name)


def build_metrics(threshold: float = config.DECISION_THRESHOLD) -> list[keras.metrics.Metric]:
    """Métricas binarias. Todas consideran ``buenas`` (1) como clase positiva."""
    return [
        keras.metrics.BinaryAccuracy(name="accuracy", threshold=threshold),
        keras.metrics.Precision(name="precision", thresholds=threshold),
        keras.metrics.Recall(name="recall", thresholds=threshold),
        keras.metrics.AUC(name="auc"),
        keras.metrics.TruePositives(name="tp", thresholds=threshold),
        keras.metrics.TrueNegatives(name="tn", thresholds=threshold),
        keras.metrics.FalsePositives(name="fp", thresholds=threshold),   # malas aprobadas (crítico)
        keras.metrics.FalseNegatives(name="fn", thresholds=threshold),   # buenas rechazadas
    ]


def compile_model(
    model: keras.Model,
    learning_rate: float = config.LEARNING_RATE,
    threshold: float = config.DECISION_THRESHOLD,
) -> keras.Model:
    """Compila con Adam + entropía cruzada binaria y las métricas del proyecto."""
    if learning_rate <= 0:
        raise ValueError("learning_rate debe ser positiva.")
    # ALGORITMO DE APRENDIZAJE: Adam ajusta los pesos (retropropagación) para reducir la
    # entropía cruzada binaria (qué tan lejos está la predicción de la etiqueta).
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=build_metrics(threshold),
    )
    return model


def create_model(input_shape: tuple[int, int, int] | None = None, **kwargs) -> keras.Model:
    """Atajo: construye y compila con la configuración del proyecto."""
    lr = kwargs.pop("learning_rate", config.LEARNING_RATE)
    model = build_model(input_shape or default_input_shape(), **kwargs)
    return compile_model(model, learning_rate=lr)


# ---------------------------------------------------------------------------
# Verificación técnica de la salida (NO es una clasificación válida)
# ---------------------------------------------------------------------------

def check_prediction(
    model: keras.Model,
    batch: np.ndarray | tf.Tensor,
    threshold: float = config.DECISION_THRESHOLD,
) -> dict:
    """Ejecuta una propagación hacia adelante y comprueba la salida.

    Comprueba que la salida tenga forma ``(n, 1)``, sea finita y esté en [0, 1],
    y aplica el mapeo ``probabilidad >= umbral -> buenas (1)``.

    Con un modelo SIN ENTRENAR las probabilidades son ruido de la inicialización:
    el resultado solo demuestra que la tubería funciona, no clasifica tapas.
    """
    batch = tf.convert_to_tensor(batch, dtype=tf.float32)
    expected = tuple(model.input_shape[1:])
    if batch.ndim != 4 or tuple(batch.shape[1:]) != expected:
        raise PredictionCheckError(f"Entrada con forma {tuple(batch.shape)}; se esperaba (n, {expected}).")
    probs = np.asarray(model(batch, training=False))
    if probs.shape != (batch.shape[0], 1):
        raise PredictionCheckError(f"Salida con forma {probs.shape}; se esperaba ({batch.shape[0]}, 1).")
    if not np.all(np.isfinite(probs)):
        raise PredictionCheckError("La salida contiene NaN o infinitos.")
    if probs.min() < 0.0 or probs.max() > 1.0:
        raise PredictionCheckError("La salida sigmoide salió del intervalo [0, 1].")
    labels = (probs[:, 0] >= threshold).astype(int)
    return {
        "probabilities": probs[:, 0].tolist(),
        "labels": labels.tolist(),
        "classes": [config.LABEL_TO_CLASS[int(v)] for v in labels],
        "threshold": threshold,
        "valid_classification": False,   # se vuelve True solo con un modelo entrenado y validado
    }


# ---------------------------------------------------------------------------
# Metadatos del modelo
# ---------------------------------------------------------------------------

def count_params(model: keras.Model) -> dict[str, int]:
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    non_trainable = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return {"trainable": trainable, "non_trainable": non_trainable, "total": trainable + non_trainable}


def build_metadata(
    model: keras.Model,
    states: list[str],
    model_file: str | None = None,
    extra: dict | None = None,
    preprocessing: CapROI | None = None,
) -> dict:
    """Describe el modelo de forma que la inferencia pueda reproducir el preprocesamiento."""
    unknown = [s for s in states if s not in MODEL_STATES]
    if unknown:
        raise ValueError(f"Estados desconocidos: {unknown}")
    height, width, channels = (int(d) for d in model.input_shape[1:])
    data = {
        "model_name": config.MODEL_NAME,
        "architecture_version": config.MODEL_ARCHITECTURE_VERSION,
        "input": {"height": height, "width": width, "channels": channels, "color_order": "RGB"},
        "class_mapping": dict(config.CLASS_MAPPING),
        "positive_class": "buenas",
        "output_activation": "sigmoid",
        "output_meaning": "probabilidad de que la taparrosca sea buena (clase 1)",
        "preprocessing": {
            "function": "software.image_processing.prepare_for_model",
            "steps": ["recorte de ROI si existe", f"cuadrado sin deformar ({config.ASPECT_STRATEGY})",
                      f"redimensionado a {height}x{width} (INTER_AREA al reducir)", "BGR -> RGB"],
            "aspect_strategy": config.ASPECT_STRATEGY,
            "dtype_input": "uint8 0-255 convertido a float32",
        },
        "normalization": "capa Rescaling(1/255) dentro del modelo (una sola vez)",
        "decision_threshold": config.DECISION_THRESHOLD,
        "threshold_status": "provisional (se ajustará con validación en la Fase 6)",
        "states": list(states),
        "trained": STATE_TRAINED in states,
        "validated": STATE_VALIDATED in states,
        "parameters": count_params(model),
        "model_file": model_file,
        "production_format": ".keras",
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    if uses_normalized_input(model):
        crop = preprocessing if preprocessing is not None else CapROI.from_env()
        data["input"]["color_order"] = "gris replicado"
        data["preprocessing"] = {
            "version": PREPROCESSING_VERSION,
            "function": "software.preprocessing.preprocess_cap_image",
            "roi": asdict(crop),
            "steps": ["recorte central", "escala de grises", "CLAHE", "redimensionado"],
            "dtype_input": "float32 [0, 1]",
        }
        data["normalization"] = "preprocess_cap_image divide los píxeles por 255"
    if extra:
        data.update(extra)
    return data


def write_metadata(metadata: dict, path: Path = config.MODEL_METADATA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def save_model(model: keras.Model, path: Path, trained: bool) -> Path:
    """Guarda en formato ``.keras``.

    Protección: un modelo sin entrenar NO puede guardarse con el nombre del
    modelo final (``config.MODEL_PATH``).
    """
    path = Path(path)
    if path.suffix != ".keras":
        raise ValueError("El formato del proyecto es .keras.")
    if not trained and path.resolve() == Path(config.MODEL_PATH).resolve():
        raise ValueError("Un modelo sin entrenar no puede guardarse como el modelo final.")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


def load_model(path: Path) -> keras.Model:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el modelo {path}.")
    return keras.models.load_model(path)


def expected_param_count(
    input_channels: int = 3,
    conv_filters: tuple[int, ...] = config.CONV_FILTERS,
    dense_units: int = config.DENSE_UNITS,
) -> int:
    """Parámetros teóricos: Conv = (3*3*c_in + 1)*c_out; Dense = (n_in + 1)*n_out."""
    total, c_in = 0, input_channels
    for c_out in conv_filters:
        total += (3 * 3 * c_in + 1) * c_out
        c_in = c_out
    total += (c_in + 1) * dense_units + (dense_units + 1) * 1
    return total
