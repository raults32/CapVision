"""Pruebas básicas del entorno.

No requieren imágenes, modelos entrenados ni cámara. Ejecutar con:

    python -m pytest
"""

import importlib
import os
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from software import config  # noqa: E402

DEPENDENCIAS = ["tensorflow", "keras", "cv2", "numpy", "matplotlib", "sklearn", "PIL"]


# --- Importación de dependencias -------------------------------------------

@pytest.mark.parametrize("modulo", DEPENDENCIAS)
def test_importar_dependencia(modulo):
    """Cada dependencia de requirements.txt debe poder importarse."""
    assert importlib.import_module(modulo) is not None


def test_tkinter_disponible():
    """Tkinter forma parte de la instalación de Python (no de pip)."""
    import tkinter

    assert tkinter.TkVersion >= 8.6


# --- Carpetas y rutas -------------------------------------------------------

@pytest.mark.parametrize("carpeta", config.REQUIRED_DIRECTORIES, ids=lambda p: p.name)
def test_carpetas_existen(carpeta):
    assert carpeta.is_dir(), f"Falta la carpeta {carpeta}"


def test_raiz_del_proyecto_correcta():
    """PROJECT_ROOT debe ser la carpeta que contiene software/config.py."""
    assert (config.PROJECT_ROOT / "software" / "config.py").is_file()
    assert (config.PROJECT_ROOT / "requirements.txt").is_file()


def test_rutas_dentro_del_proyecto():
    """Todas las rutas se derivan de PROJECT_ROOT (sin rutas absolutas fijas)."""
    for carpeta in config.REQUIRED_DIRECTORIES:
        assert carpeta.is_absolute()
        assert carpeta.is_relative_to(config.PROJECT_ROOT)
    assert config.GOOD_DIR.parent == config.DATASET_DIR
    assert config.BAD_DIR.parent == config.DATASET_DIR
    assert config.GOOD_DIR.name == "buenas"
    assert config.BAD_DIR.name == "malas"


def test_rutas_son_pathlib():
    for carpeta in config.REQUIRED_DIRECTORIES:
        assert isinstance(carpeta, Path)


# --- Mapeo de clases --------------------------------------------------------

def test_mapeo_de_clases():
    """buenas = 1 (TRUE, aprobada); malas = 0 (FALSE, no aprobada)."""
    assert config.CLASS_MAPPING == {"malas": 0, "buenas": 1}
    assert config.LABEL_TO_CLASS == {0: "malas", 1: "buenas"}


def test_clases_coinciden_con_carpetas():
    assert set(config.CLASS_MAPPING) == {config.GOOD_DIR.name, config.BAD_DIR.name}


def test_proporciones_de_division_suman_uno():
    assert sum(config.SPLIT_RATIOS.values()) == pytest.approx(1.0)


# --- Funcionamiento básico de las librerías ----------------------------------

def test_tensorflow_operacion_basica():
    import tensorflow as tf

    resultado = tf.reduce_sum(tf.constant([1.0, 2.0, 3.0]))
    assert float(resultado) == pytest.approx(6.0)


def test_keras_construye_cnn_minima():
    """Construye (sin entrenar) una CNN mínima con la forma de entrada configurada."""
    import keras
    import numpy as np

    alto, ancho = config.IMAGE_SIZE
    modelo = keras.Sequential([
        keras.Input(shape=(alto, ancho, config.IMAGE_CHANNELS)),
        keras.layers.Conv2D(4, 3, activation="relu"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    salida = modelo.predict(np.zeros((1, alto, ancho, config.IMAGE_CHANNELS)), verbose=0)
    assert salida.shape == (1, 1)
    assert 0.0 <= float(salida[0, 0]) <= 1.0


def test_opencv_y_numpy():
    import cv2
    import numpy as np

    imagen = np.zeros((10, 10, 3), dtype=np.uint8)
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    assert gris.shape == (10, 10)


def test_pillow_y_numpy():
    import numpy as np
    from PIL import Image

    imagen = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    assert imagen.size == (8, 8)


def test_scikit_learn_matriz_confusion():
    from sklearn.metrics import confusion_matrix

    matriz = confusion_matrix([1, 0, 1, 0], [1, 0, 0, 0], labels=[0, 1])
    assert matriz.tolist() == [[2, 0], [1, 1]]


def test_matplotlib_sin_ventana():
    import matplotlib

    matplotlib.use("Agg")  # backend sin interfaz gráfica para pruebas
    import matplotlib.pyplot as plt

    figura, eje = plt.subplots()
    eje.plot([0, 1], [0, 1])
    plt.close(figura)
