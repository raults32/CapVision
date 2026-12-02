"""Funciones reutilizables de procesamiento básico de imágenes.

Las imágenes se manejan como arreglos NumPy en el formato de OpenCV:
``(alto, ancho, canales)`` con ``dtype uint8`` y canales en orden **BGR**.

Principios:
- Ninguna función modifica la imagen recibida; siempre se devuelve una nueva.
- No se aplica normalización ni filtros. La normalización a [0, 1] la realiza
  la capa ``Rescaling`` DENTRO del modelo (Fase 5), así que aquí nunca se divide
  entre 255 (normalizar dos veces dejaría los valores en [0, 0.004]).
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


ASPECT_STRATEGIES = ("pad", "crop")


def parse_roi(text: str | None) -> Rect | None:
    """Convierte ``"x,y,w,h"`` (formato de los metadatos) en ``Rect``; vacío -> ``None``."""
    if text is None or not str(text).strip():
        return None
    parts = str(text).split(",")
    if len(parts) != 4:
        raise ValueError(f"ROI inválida '{text}': se esperaba 'x,y,ancho,alto'.")
    try:
        x, y, w, h = (int(float(v)) for v in parts)
    except ValueError as exc:
        raise ValueError(f"ROI inválida '{text}': contiene valores no numéricos.") from exc
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise ValueError(f"ROI inválida '{text}': coordenadas negativas o tamaño nulo.")
    return x, y, w, h


def make_square(image: np.ndarray, strategy: str = config.ASPECT_STRATEGY) -> np.ndarray:
    """Lleva la imagen a proporción 1:1 SIN deformarla.

    - ``"pad"``: añade bandas negras centradas (letterbox). No se pierde ningún
      píxel; la banda es igual para ambas clases, por lo que no aporta
      información de la etiqueta siempre que todas las fotos tengan la misma
      orientación y resolución.
    - ``"crop"``: recorta el cuadrado central. Se pierden los bordes; útil
      cuando la tapa siempre está centrada.
    """
    validate_image(image)
    if strategy not in ASPECT_STRATEGIES:
        raise ValueError(f"Estrategia de aspecto desconocida '{strategy}'. Use {ASPECT_STRATEGIES}.")
    height, width = image.shape[:2]
    if height == width:
        return image.copy()
    side_max, side_min = max(height, width), min(height, width)
    if strategy == "crop":
        x = (width - side_min) // 2
        y = (height - side_min) // 2
        return image[y:y + side_min, x:x + side_min].copy()
    top = (side_max - height) // 2
    left = (side_max - width) // 2
    return cv2.copyMakeBorder(
        image, top, side_max - height - top, left, side_max - width - left,
        cv2.BORDER_CONSTANT, value=0,
    )


def prepare_for_model(
    image: np.ndarray,
    roi: Rect | None = None,
    size: tuple[int, int] = config.IMAGE_SIZE,
    aspect_strategy: str = config.ASPECT_STRATEGY,
) -> np.ndarray:
    """Preprocesamiento CANÓNICO de la CNN (entrenamiento, validación, prueba e inferencia).

    Pasos:
    1. Recorte de la ROI si se proporciona (la ROI del proyecto ya es cuadrada).
    2. Si la región no es cuadrada: ``make_square`` (``pad`` o ``crop``), para no
       deformar la taparrosca al redimensionar.
    3. Redimensionado a ``size = (alto, ancho)`` (``INTER_AREA`` al reducir).
    4. Conversión BGR -> RGB.

    Devuelve ``uint8`` en [0, 255] SIN normalizar: la capa ``Rescaling(1/255)``
    del modelo hace la normalización una sola vez.
    """
    validate_image(image)
    region = crop_roi(image, roi) if roi is not None else image
    if size[0] == size[1] and region.shape[0] != region.shape[1]:
        region = make_square(region, aspect_strategy)
    return bgr_to_rgb(resize_image(region, size))


def compute_inspection_roi(
    frame_shape: tuple[int, ...],
    size_ratio: float = config.ROI_SIZE_RATIO,
    offset_x: float = config.ROI_OFFSET_X,
    offset_y: float = config.ROI_OFFSET_Y,
    rect: Rect | None = config.ROI_RECT,
) -> Rect:
    """ROI de la inspección en tiempo real (Fase 8), siempre dentro del fotograma.

    - Con ``rect`` se usa ese rectángulo fijo (recortado a los límites).
    - Si no, el cuadrado centrado de ``compute_centered_roi`` (el mismo de la
      recolección del dataset) desplazado ``offset_x``/``offset_y`` (fracción
      del ancho/alto). Se adapta a cualquier resolución.
    """
    if rect is not None:
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            raise ValueError(f"ROI inválida {rect}: ancho y alto deben ser positivos.")
        return clamp_rect(rect, frame_shape)
    x, y, w, h = compute_centered_roi(frame_shape, size_ratio)
    height, width = int(frame_shape[0]), int(frame_shape[1])
    x = min(max(0, x + int(offset_x * width)), width - w)
    y = min(max(0, y + int(offset_y * height)), height - h)
    return x, y, w, h
