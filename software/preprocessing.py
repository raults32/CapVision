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
    focus_cap: bool = False

    def __post_init__(self):
        if not 0 < self.size_ratio <= 1:
            raise ValueError("El tamaño relativo de la ROI debe estar en (0, 1].")
        if not all(isfinite(v) and abs(v) <= 1 for v in (self.offset_x, self.offset_y)):
            raise ValueError("Los desplazamientos de la ROI deben estar entre -1 y 1.")

    @classmethod
    def from_env(cls):
        focus_raw = os.getenv("TAPAVISION_CAP_FOCUS", "0").strip().lower()
        return cls(
            size_ratio=float(os.getenv("TAPAVISION_CAP_ROI_SIZE_RATIO", "0.50")),
            offset_x=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_X", "0")),
            offset_y=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_Y", "0")),
            focus_cap=focus_raw in ("1", "true", "si", "sí", "yes"),
        )

    @classmethod
    def from_metadata(cls, preprocessing):
        if preprocessing.get("version") != PREPROCESSING_VERSION:
            return None
        roi = preprocessing["roi"]
        return cls(
            roi["size_ratio"],
            roi["offset_x"],
            roi["offset_y"],
            bool(roi.get("focus_cap", False)),
        )

    def rect(self, shape: tuple[int, ...]) -> Rect:
        return compute_inspection_roi(shape, self.size_ratio, self.offset_x, self.offset_y, None)


def uses_normalized_input(model) -> bool:
    layers = getattr(model, "layers", ())
    return bool(layers and getattr(layers[0], "name", None) == NORMALIZED_INPUT_NAME)


def focus_cap_square(equalized: np.ndarray) -> np.ndarray:
    """Localiza y centra la taparrosca a partir de la energía de sus estrías verticales,
    preservando el aro inferior y excluyendo paredes o el borde frontal de la caja."""
    h, w = equalized.shape[:2]
    if min(h, w) < 48:
        return equalized

    blur = cv2.GaussianBlur(equalized, (3, 3), 0)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    rib = np.maximum(0.0, gx - 0.60 * gy)

    mx, my = max(2, int(w * 0.04)), max(2, int(h * 0.04))
    rib[:my, :] = 0.0
    rib[h - my:, :] = 0.0
    rib[:, :mx] = 0.0
    rib[:, w - mx:] = 0.0

    col_energy = np.percentile(rib[int(h * 0.08):int(h * 0.88), :], 85, axis=0).astype(np.float32)
    col_smooth = cv2.GaussianBlur(col_energy.reshape(1, -1), (max(9, (w // 10) | 1), 1), 0).ravel()
    c_max = float(col_smooth.max())
    if c_max < 0.9:
        band = equalized[int(h * 0.16):int(h * 0.80), :]
        pad = (w - band.shape[0]) // 2
        return cv2.copyMakeBorder(band, pad, w - band.shape[0] - pad, 0, 0, cv2.BORDER_REPLICATE)

    xs = np.where(col_smooth >= c_max * 0.30)[0]
    splits = np.where(np.diff(xs) > max(6, w // 12))[0]
    x_run = max(np.split(xs, splits + 1), key=lambda r: float(col_smooth[r].sum()))
    bx0, bx1 = int(x_run[0]), int(x_run[-1]) + 1
    bw = bx1 - bx0
    if bw < int(w * 0.16):
        band = equalized[int(h * 0.16):int(h * 0.80), :]
        pad = (w - band.shape[0]) // 2
        return cv2.copyMakeBorder(band, pad, w - band.shape[0] - pad, 0, 0, cv2.BORDER_REPLICATE)

    row_energy = np.percentile(rib[:, bx0:bx1], 80, axis=1).astype(np.float32)
    row_smooth = cv2.GaussianBlur(row_energy.reshape(-1, 1), (1, max(7, (h // 16) | 1)), 0).ravel()
    r_max = float(row_smooth.max())
    if r_max < 1.1:
        band = equalized[int(h * 0.16):int(h * 0.80), :]
        pad = (w - band.shape[0]) // 2
        return cv2.copyMakeBorder(band, pad, w - band.shape[0] - pad, 0, 0, cv2.BORDER_REPLICATE)

    ys = np.where(row_smooth >= r_max * 0.30)[0]
    ys_splits = np.where(np.diff(ys) > max(5, h // 16))[0]
    y_run = max(np.split(ys, ys_splits + 1), key=lambda r: float(row_smooth[r].sum()))
    ry0, ry1 = int(y_run[0]), int(y_run[-1]) + 1
    rib_h = max(ry1 - ry0, int(bw * 0.28))

    cap_top = max(0, ry0 - int(bw * 0.10))
    cap_bot = min(h, max(ry1 + int(rib_h * 0.68), ry0 + int(bw * 0.74)))

    # Cortar antes de un escalón horizontal de ancho completo (borde frontal de la caja)
    horiz_step = np.maximum(0.0, gy - 0.8 * gx).mean(axis=1)
    step_start = max(ry1 + int(rib_h * 0.25), int(h * 0.62))
    if step_start < cap_bot:
        sub_step = horiz_step[step_start:cap_bot]
        if len(sub_step) and float(sub_step.max()) > 10.0:
            edge_y = step_start + int(np.argmax(sub_step))
            if edge_y + 3 < h and float((blur[edge_y + 2, :] < np.percentile(blur, 65)).mean()) > 0.75:
                cap_bot = min(cap_bot, edge_y - 2)

    x0 = max(0, bx0 - int(bw * 0.12))
    x1 = min(w, bx1 + int(bw * 0.12))
    crop = equalized[cap_top:cap_bot, x0:x1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    pt = (side - ch) // 2
    pb = side - ch - pt
    pl = (side - cw) // 2
    pr = side - cw - pl
    return cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)


CAP_BOX_MARGIN = 1.6


def square_around_box(region: np.ndarray, box: Rect, margin: float = CAP_BOX_MARGIN) -> np.ndarray:
    """Recorte cuadrado centrado en ``box`` (x, y, ancho, alto en píxeles de ``region``).

    El lado es ``margin`` veces el lado mayor de la caja; lo que sale de la imagen
    se rellena replicando el borde. Deja la tapa dominando la imagen sin cortarla,
    para que ``focus_cap_square`` la encuadre igual que en las fotos de entrenamiento.
    """
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError("La caja de la taparrosca debe tener ancho y alto positivos.")
    side = max(8, int(round(max(w, h) * margin)))
    x0 = int(round(x + w / 2 - side / 2))
    y0 = int(round(y + h / 2 - side / 2))
    padded = cv2.copyMakeBorder(region, side, side, side, side, cv2.BORDER_REPLICATE)
    return padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side].copy()


def preprocess_cap_image(image: np.ndarray, *, size: tuple[int, int] = config.IMAGE_SIZE,
                         crop: CapROI | None = None, roi: Rect | None = None,
                         cap_box: Rect | None = None) -> np.ndarray:
    """Imagen BGR uint8 a tres canales float32 en [0, 1].

    ``cap_box`` (opcional, en píxeles de la ROI) es la caja de la taparrosca que
    entrega el detector de presencia con el fondo calibrado. Solo se usa con
    ``focus_cap``: primero se recorta un cuadrado alrededor de la tapa y después
    ``focus_cap_square`` la encuadra, así el fondo de la caja o la mesa no confunde
    al localizador por estrías.
    """
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Se requiere una imagen BGR uint8.")
    cfg_crop = crop if crop is not None else CapROI.from_env()
    if roi is None:
        roi = cfg_crop.rect(image.shape)
    region = crop_roi(image, roi)
    if cfg_crop.focus_cap and cap_box is not None:
        region = square_around_box(region, cap_box)
    gray = region.reshape(region.shape[:2]) if region.ndim == 2 or region_bgr_channels(region) == 1 else (
        cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    )
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if cfg_crop.focus_cap:
        equalized = focus_cap_square(equalized)
        resized = resize_image(equalized, size)
        blur = cv2.GaussianBlur(resized, (3, 3), 0)
        gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
        gx_norm = np.clip(gx / (float(np.percentile(gx, 99)) + 1e-5), 0.0, 1.0)
        gy_norm = np.clip(gy / (float(np.percentile(gy, 99)) + 1e-5), 0.0, 1.0)
        gray_norm = resized.astype(np.float32) / np.float32(255)
        return np.stack([gray_norm, gx_norm, gy_norm], axis=-1).astype(np.float32)
    resized = resize_image(equalized, size)
    return np.repeat(resized[..., None], 3, axis=-1).astype(np.float32) / np.float32(255)


def region_bgr_channels(region: np.ndarray) -> int:
    return 1 if region.ndim == 2 else region.shape[2]
