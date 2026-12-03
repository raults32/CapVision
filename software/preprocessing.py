"""Entrada común de la CNN entrenada con CLAHE."""

import os
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from software import config
from software.image_processing import Rect, compute_inspection_roi, crop_roi, resize_image, validate_image

NORMALIZED_INPUT_NAME = "imagen_clahe_v1"
PREPROCESSING_VERSION = "clahe_v1"


@dataclass(frozen=True)
class CapROI:
    size_ratio: float = 0.50
    offset_x: float = 0.0
    offset_y: float = 0.0

    def __post_init__(self):
        if not 0 < self.size_ratio <= 1:
            raise ValueError("El tamaño relativo de la ROI debe estar en (0, 1].")
        if not all(isfinite(v) and abs(v) <= 1 for v in (self.offset_x, self.offset_y)):
            raise ValueError("Los desplazamientos de la ROI deben estar entre -1 y 1.")

    @classmethod
    def from_env(cls):
        return cls(
            size_ratio=float(os.getenv("TAPAVISION_CAP_ROI_SIZE_RATIO", "0.50")),
            offset_x=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_X", "0")),
            offset_y=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_Y", "0")),
        )

    @classmethod
    def from_metadata(cls, preprocessing):
        if preprocessing.get("version") != PREPROCESSING_VERSION:
            return None
        roi = preprocessing["roi"]
        return cls(roi["size_ratio"], roi["offset_x"], roi["offset_y"])

    def rect(self, shape: tuple[int, ...]) -> Rect:
        return compute_inspection_roi(shape, self.size_ratio, self.offset_x, self.offset_y, None)


def uses_normalized_input(model) -> bool:
    layers = getattr(model, "layers", ())
    return bool(layers and getattr(layers[0], "name", None) == NORMALIZED_INPUT_NAME)


def preprocess_cap_image(image: np.ndarray, *, size: tuple[int, int] = config.IMAGE_SIZE,
                         crop: CapROI | None = None, roi: Rect | None = None) -> np.ndarray:
    """Imagen BGR uint8 a tres canales de gris float32 en [0, 1].

    Una ROI explícita permite usar el mismo rectángulo de la vista de cámara.
    En su ausencia se calcula una ROI central relativa al tamaño del fotograma.
    """
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Se requiere una imagen BGR uint8.")
    if roi is None:
        roi = (crop if crop is not None else CapROI.from_env()).rect(image.shape)
    region = crop_roi(image, roi)
    gray = region.reshape(region.shape[:2]) if region.ndim == 2 or region.shape[2] == 1 else (
        cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    )
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    resized = resize_image(equalized, size)
    return np.repeat(resized[..., None], 3, axis=-1).astype(np.float32) / np.float32(255)
