"""Funciones reutilizables de procesamiento básico de imágenes.

Las imágenes se manejan como arreglos NumPy en el formato de OpenCV:
``(alto, ancho, canales)`` con ``dtype uint8`` y canales en orden **BGR**.

Principios:
- Ninguna función modifica la imagen recibida; siempre se devuelve una nueva.
- No se aplica normalización ni filtros: el preprocesamiento definitivo de la
  CNN se decidirá y documentará al construir el modelo.
"""

from __future__ import annotations

import cv2
import numpy as np

from software import config

# Rectángulo como (x, y, ancho, alto) en píxeles, con origen en la esquina
# superior izquierda (convención de OpenCV).
Rect = tuple[int, int, int, int]


class ImageError(ValueError):
    """Error lanzado cuando una imagen no es válida para procesarse."""


def is_valid_image(image: object) -> bool:
    """Indica si ``image`` es una imagen utilizable.

    Se acepta un arreglo NumPy ``uint8`` no vacío en escala de grises
    ``(alto, ancho)`` o con 1, 3 o 4 canales ``(alto, ancho, canales)``.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        return False
    if image.dtype != np.uint8:
        return False
    if image.ndim == 2:
        return True
    return image.ndim == 3 and image.shape[2] in (1, 3, 4)


def validate_image(image: object) -> np.ndarray:
    """Devuelve la imagen si es válida; si no, lanza ``ImageError`` con la causa."""
    if image is None:
        raise ImageError("La imagen está vacía (None): no se recibió ningún fotograma.")
    if not isinstance(image, np.ndarray):
        raise ImageError(f"Se esperaba un arreglo NumPy y se recibió {type(image).__name__}.")
    if image.size == 0:
        raise ImageError("La imagen no contiene píxeles (fotograma vacío).")
    if not is_valid_image(image):
        raise ImageError(
            f"Formato de imagen no soportado: forma {image.shape}, tipo {image.dtype}."
        )
    return image


def compute_centered_roi(frame_shape: tuple[int, ...], size_ratio: float = config.ROI_SIZE_RATIO) -> Rect:
    """Calcula una región de inspección cuadrada y centrada.

    El lado del cuadrado es ``size_ratio`` multiplicado por el lado menor del
    fotograma, por lo que se adapta a cualquier resolución y siempre queda
    dentro de los límites de la imagen.

    Args:
        frame_shape: ``image.shape`` del fotograma (alto, ancho[, canales]).
        size_ratio: fracción del lado menor, en el intervalo (0, 1].

    Returns:
        Rectángulo ``(x, y, ancho, alto)``.
    """
    if not 0 < size_ratio <= 1:
        raise ValueError("La proporción de la ROI debe estar en el intervalo (0, 1].")
    height, width = int(frame_shape[0]), int(frame_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("Las dimensiones del fotograma deben ser positivas.")

    side = max(1, int(min(height, width) * size_ratio))
    x = (width - side) // 2
    y = (height - side) // 2
    return clamp_rect((x, y, side, side), frame_shape)


def clamp_rect(rect: Rect, frame_shape: tuple[int, ...]) -> Rect:
    """Ajusta un rectángulo para que quede completamente dentro de la imagen."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    x, y, w, h = rect
    x = min(max(0, x), width - 1)
    y = min(max(0, y), height - 1)
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def crop_roi(image: np.ndarray, rect: Rect) -> np.ndarray:
    """Devuelve una COPIA del recorte de ``rect``; el original no se modifica."""
    validate_image(image)
    x, y, w, h = clamp_rect(rect, image.shape)
    return image[y:y + h, x:x + w].copy()


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Redimensiona a ``size = (alto, ancho)``.

    Usa ``INTER_AREA`` al reducir (evita aliasing) e ``INTER_LINEAR`` al ampliar.
    """
    validate_image(image)
    target_h, target_w = size
    if target_h <= 0 or target_w <= 0:
        raise ValueError("El tamaño de destino debe ser positivo.")
    shrinking = target_h * target_w < image.shape[0] * image.shape[1]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    # OpenCV recibe el tamaño como (ancho, alto).
    return cv2.resize(image, (target_w, target_h), interpolation=interpolation)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convierte una imagen de OpenCV (BGR, BGRA o gris) a RGB de 3 canales.

    TensorFlow, Matplotlib y Pillow esperan el orden RGB.
    """
    validate_image(image)
    if image.ndim == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_for_model(
    image: np.ndarray,
    roi: Rect | None = None,
    size: tuple[int, int] = config.IMAGE_SIZE,
) -> np.ndarray:
    """Prepara una imagen como entrada PROVISIONAL de un modelo.

    Pasos: recorte opcional de la ROI -> redimensionado a ``size`` -> RGB.
    Devuelve ``uint8`` en [0, 255] SIN normalizar; la normalización definitiva
    se decidirá al construir la CNN.
    """
    validate_image(image)
    region = crop_roi(image, roi) if roi is not None else image
    return bgr_to_rgb(resize_image(region, size))
