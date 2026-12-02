"""Utilidades compartidas por las pruebas del dataset.

Las imágenes son SINTÉTICAS (ruido aleatorio) y se crean en carpetas
temporales de pytest: nunca se escriben en el dataset real.
"""

import cv2
import numpy as np
import pytest

from software.dataset_manager import DatasetManager


def synthetic_image(seed: int = 0, width: int = 320, height: int = 240, low: int = 60, high: int = 200) -> np.ndarray:
    """Imagen BGR con textura (nítida y de brillo medio)."""
    return np.random.default_rng(seed).integers(low, high, (height, width, 3), dtype=np.uint8)


def encode(image: np.ndarray, extension: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(extension, image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def make_image():
    return synthetic_image


@pytest.fixture
def write_image():
    """Escribe una imagen sintética en disco y devuelve la ruta."""
    def _write(path, image=None, seed=0, extension=None):
        image = synthetic_image(seed) if image is None else image
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode(image, extension or path.suffix))
        return path
    return _write


@pytest.fixture
def manager(tmp_path):
    """DatasetManager sobre una carpeta temporal con la estructura creada."""
    m = DatasetManager(tmp_path / "dataset")
    m.ensure_structure()
    return m
