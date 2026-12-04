"""PREPROCESAMIENTO: convierte la foto de la cámara en la entrada de la CNN.

Es el MISMO código para entrenar, para el examen (test) y para la cámara en vivo,
así la red siempre ve las imágenes preparadas igual.

Mapa de este archivo (busca los títulos "SECCIÓN"):

    SECCIÓN 1. Región de inspección (ROI) ............ CapROI
    SECCIÓN 2. CLAHE (contraste por zonas) ........... aplicar_clahe()
    SECCIÓN 3. Filtro Sobel (bordes) ................. bordes_sobel(), canales_de_bordes()
    SECCIÓN 4. Recorte automático de la tapa ......... focus_cap_square(), square_around_box()
    SECCIÓN 5. Proceso completo (lo que usa la red) .. preprocess_cap_image()

Flujo de una foto (modelo actual, con ``focus_cap``):

    foto BGR -> recorte ROI -> [caja del detector] -> gris -> CLAHE
             -> recorte de la tapa -> 128x128 -> 3 canales:
                canal 0 = gris con CLAHE
                canal 1 = Sobel X (bordes verticales: estrías)
                canal 2 = Sobel Y (bordes horizontales: aro y base)
"""

import os
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from software import config
from software.image_processing import Rect, compute_inspection_roi, crop_roi, resize_image, validate_image

NORMALIZED_INPUT_NAME = "imagen_clahe_v1"
PREPROCESSING_VERSION = "clahe_v1"

# Parámetros de CLAHE (SECCIÓN 2)
CLAHE_CLIP_LIMIT = 2.0          # cuánto se permite subir el contraste en cada zona
CLAHE_TILE_GRID = (8, 8)        # la imagen se divide en 8x8 zonas

# Margen del recorte alrededor de la caja del detector de presencia (SECCIÓN 4)
CAP_BOX_MARGIN = 1.6


# =============================================================================
# SECCIÓN 1. REGIÓN DE INSPECCIÓN (ROI)
# Recuadro central de la imagen donde se coloca la tapa (el que se ve en la app).
# =============================================================================

@dataclass(frozen=True)
class CapROI:
    """Recuadro de inspección y si se recorta la tapa automáticamente.

    ``size_ratio``: tamaño del recuadro respecto al lado menor de la foto (0.5 = la mitad).
    ``offset_x`` / ``offset_y``: desplazamiento del recuadro desde el centro.
    ``focus_cap``: True = recortar la tapa y agregar los canales de bordes Sobel.
    """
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
        """Configuración desde variables de entorno (se usa al entrenar)."""
        focus_raw = os.getenv("TAPAVISION_CAP_FOCUS", "0").strip().lower()
        return cls(
            size_ratio=float(os.getenv("TAPAVISION_CAP_ROI_SIZE_RATIO", "0.50")),
            offset_x=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_X", "0")),
            offset_y=float(os.getenv("TAPAVISION_CAP_ROI_OFFSET_Y", "0")),
            focus_cap=focus_raw in ("1", "true", "si", "sí", "yes"),
        )

    @classmethod
    def from_metadata(cls, preprocessing):
        """Configuración guardada junto al modelo (models/metadata.json)."""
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
        """Rectángulo (x, y, ancho, alto) del recuadro para una foto de forma ``shape``."""
        return compute_inspection_roi(shape, self.size_ratio, self.offset_x, self.offset_y, None)


def uses_normalized_input(model) -> bool:
    """True si el modelo espera la entrada de este archivo (ya normalizada en [0, 1])."""
    layers = getattr(model, "layers", ())
    return bool(layers and getattr(layers[0], "name", None) == NORMALIZED_INPUT_NAME)


def region_bgr_channels(region: np.ndarray) -> int:
    return 1 if region.ndim == 2 else region.shape[2]


def a_gris(region: np.ndarray) -> np.ndarray:
    """Convierte la región a escala de grises (si ya es gris, la deja igual).

    Se usa gris para que la red se fije en la FORMA de la tapa y no en su color.
    """
    if region.ndim == 2 or region_bgr_channels(region) == 1:
        return region.reshape(region.shape[:2])
    return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)


# =============================================================================
# SECCIÓN 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
# Sube el contraste por zonas: resalta estrías y aro aunque la luz no sea pareja.
# =============================================================================

def aplicar_clahe(gray: np.ndarray) -> np.ndarray:
    """CLAHE sobre una imagen gris uint8.

    Divide la imagen en 8x8 zonas y ecualiza el histograma de cada una por
    separado; ``clipLimit`` evita que el ruido se amplifique demasiado.
    """
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(gray)


# =============================================================================
# SECCIÓN 3. FILTRO SOBEL (detección de bordes)
# Sobel X marca bordes verticales (estrías); Sobel Y marca bordes horizontales
# (aro y base). Un aro levantado o una tapa doblada se ven en Sobel Y.
# =============================================================================

def bordes_sobel(imagen_suavizada: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (|Sobel X|, |Sobel Y|) en float32, con un kernel de 3x3."""
    gx = np.abs(cv2.Sobel(imagen_suavizada, cv2.CV_32F, 1, 0, ksize=3))   # cambios de izquierda a derecha
    gy = np.abs(cv2.Sobel(imagen_suavizada, cv2.CV_32F, 0, 1, ksize=3))   # cambios de arriba a abajo
    return gx, gy


def canales_de_bordes(resized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canales 1 y 2 de la entrada de la red: bordes verticales y horizontales en [0, 1].

    Se suaviza un poco (Gauss 3x3) para quitar ruido y se normaliza con el
    percentil 99, así unos pocos píxeles muy brillantes no dominan la escala.
    """
    blur = cv2.GaussianBlur(resized, (3, 3), 0)
    gx, gy = bordes_sobel(blur)
    gx_norm = np.clip(gx / (float(np.percentile(gx, 99)) + 1e-5), 0.0, 1.0)
    gy_norm = np.clip(gy / (float(np.percentile(gy, 99)) + 1e-5), 0.0, 1.0)
    return gx_norm, gy_norm


# =============================================================================
# SECCIÓN 4. RECORTE AUTOMÁTICO DE LA TAPA
# Encuentra la tapa y la centra, para que la red siempre la vea del mismo tamaño
# (en las fotos de entrenamiento y en la cámara en vivo).
# =============================================================================

def _hacer_cuadrada(img: np.ndarray) -> np.ndarray:
    """Rellena (replicando el borde) hasta que la imagen sea cuadrada, sin deformarla."""
    ch, cw = img.shape[:2]
    side = max(ch, cw)
    pt = (side - ch) // 2
    pb = side - ch - pt
    pl = (side - cw) // 2
    pr = side - cw - pl
    return cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)


def _banda_central(equalized: np.ndarray) -> np.ndarray:
    """Plan B si no se encuentra la tapa: franja central de la imagen, hecha cuadrada."""
    h, w = equalized.shape[:2]
    band = equalized[int(h * 0.16):int(h * 0.80), :]
    pad = (w - band.shape[0]) // 2
    return cv2.copyMakeBorder(band, pad, w - band.shape[0] - pad, 0, 0, cv2.BORDER_REPLICATE)


def focus_cap_square(equalized: np.ndarray) -> np.ndarray:
    """Localiza la tapa por sus ESTRÍAS (bordes verticales) y la recorta centrada.

    Pasos:
      4.1 Sobel: energía de "estrías" = bordes verticales menos horizontales.
      4.2 Columnas: dónde hay estrías -> límites izquierdo y derecho de la tapa.
      4.3 Filas: dónde hay estrías -> parte de arriba; se extiende hacia abajo
          para incluir el aro y la base.
      4.4 Si debajo hay un borde horizontal de lado a lado (orilla de la caja), se corta ahí.
      4.5 Recorte con margen y relleno hasta hacerlo cuadrado.
    Si en algún paso no encuentra la tapa, usa la franja central (``_banda_central``).
    """
    h, w = equalized.shape[:2]
    if min(h, w) < 48:
        return equalized

    # 4.1 Energía de estrías con Sobel
    blur = cv2.GaussianBlur(equalized, (3, 3), 0)
    gx, gy = bordes_sobel(blur)
    rib = np.maximum(0.0, gx - 0.60 * gy)

    mx, my = max(2, int(w * 0.04)), max(2, int(h * 0.04))      # ignora las orillas de la imagen
    rib[:my, :] = 0.0
    rib[h - my:, :] = 0.0
    rib[:, :mx] = 0.0
    rib[:, w - mx:] = 0.0

    # 4.2 Límites izquierdo y derecho (columnas con más estrías)
    col_energy = np.percentile(rib[int(h * 0.08):int(h * 0.88), :], 85, axis=0).astype(np.float32)
    col_smooth = cv2.GaussianBlur(col_energy.reshape(1, -1), (max(9, (w // 10) | 1), 1), 0).ravel()
    c_max = float(col_smooth.max())
    if c_max < 0.9:
        return _banda_central(equalized)

    xs = np.where(col_smooth >= c_max * 0.30)[0]
    splits = np.where(np.diff(xs) > max(6, w // 12))[0]
    x_run = max(np.split(xs, splits + 1), key=lambda r: float(col_smooth[r].sum()))
    bx0, bx1 = int(x_run[0]), int(x_run[-1]) + 1
    bw = bx1 - bx0
    if bw < int(w * 0.16):
        return _banda_central(equalized)

    # 4.3 Límites de arriba y abajo (filas con estrías + espacio para el aro)
    row_energy = np.percentile(rib[:, bx0:bx1], 80, axis=1).astype(np.float32)
    row_smooth = cv2.GaussianBlur(row_energy.reshape(-1, 1), (1, max(7, (h // 16) | 1)), 0).ravel()
    r_max = float(row_smooth.max())
    if r_max < 1.1:
        return _banda_central(equalized)

    ys = np.where(row_smooth >= r_max * 0.30)[0]
    ys_splits = np.where(np.diff(ys) > max(5, h // 16))[0]
    y_run = max(np.split(ys, ys_splits + 1), key=lambda r: float(row_smooth[r].sum()))
    ry0, ry1 = int(y_run[0]), int(y_run[-1]) + 1
    rib_h = max(ry1 - ry0, int(bw * 0.28))

    cap_top = max(0, ry0 - int(bw * 0.10))
    cap_bot = min(h, max(ry1 + int(rib_h * 0.68), ry0 + int(bw * 0.74)))

    # 4.4 Cortar antes de un escalón horizontal de ancho completo (borde frontal de la caja)
    horiz_step = np.maximum(0.0, gy - 0.8 * gx).mean(axis=1)
    step_start = max(ry1 + int(rib_h * 0.25), int(h * 0.62))
    if step_start < cap_bot:
        sub_step = horiz_step[step_start:cap_bot]
        if len(sub_step) and float(sub_step.max()) > 10.0:
            edge_y = step_start + int(np.argmax(sub_step))
            if edge_y + 3 < h and float((blur[edge_y + 2, :] < np.percentile(blur, 65)).mean()) > 0.75:
                cap_bot = min(cap_bot, edge_y - 2)

    # 4.5 Recorte con margen a los lados y relleno a cuadrado
    x0 = max(0, bx0 - int(bw * 0.12))
    x1 = min(w, bx1 + int(bw * 0.12))
    return _hacer_cuadrada(equalized[cap_top:cap_bot, x0:x1])


def square_around_box(region: np.ndarray, box: Rect, margin: float = CAP_BOX_MARGIN) -> np.ndarray:
    """(Solo en vivo) Recorte cuadrado alrededor de la caja que da el detector de presencia.

    ``box`` = (x, y, ancho, alto) en píxeles de ``region``. El lado del cuadrado es
    ``margin`` veces el lado mayor de la caja; lo que sale de la imagen se rellena
    replicando el borde. Así la tapa domina la imagen y ``focus_cap_square`` la
    encuadra igual que en las fotos de entrenamiento.
    """
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError("La caja de la taparrosca debe tener ancho y alto positivos.")
    side = max(8, int(round(max(w, h) * margin)))
    x0 = int(round(x + w / 2 - side / 2))
    y0 = int(round(y + h / 2 - side / 2))
    padded = cv2.copyMakeBorder(region, side, side, side, side, cv2.BORDER_REPLICATE)
    return padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side].copy()


# =============================================================================
# SECCIÓN 5. PROCESO COMPLETO: foto -> entrada de la CNN (128x128x3, valores 0 a 1)
# =============================================================================

def preprocess_cap_image(image: np.ndarray, *, size: tuple[int, int] = config.IMAGE_SIZE,
                         crop: CapROI | None = None, roi: Rect | None = None,
                         cap_box: Rect | None = None) -> np.ndarray:
    """Imagen BGR uint8 -> tres canales float32 en [0, 1] listos para la CNN.

    ``roi``: recuadro de inspección; si no se da, se calcula con ``crop``.
    ``cap_box`` (opcional, en píxeles de la ROI): caja de la tapa que entrega el
    detector de presencia en vivo. Solo se usa con ``focus_cap``.
    """
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Se requiere una imagen BGR uint8.")
    cfg_crop = crop if crop is not None else CapROI.from_env()

    # Paso 1. Recortar el recuadro de inspección (ROI)
    if roi is None:
        roi = cfg_crop.rect(image.shape)
    region = crop_roi(image, roi)

    # Paso 2. (Solo en vivo) acercarse a la caja que encontró el detector de presencia
    if cfg_crop.focus_cap and cap_box is not None:
        region = square_around_box(region, cap_box)

    # Paso 3. Escala de grises
    gray = a_gris(region)

    # Paso 4. CLAHE: contraste por zonas  -> SECCIÓN 2
    equalized = aplicar_clahe(gray)

    if cfg_crop.focus_cap:
        # Paso 5. Recortar y centrar la tapa  -> SECCIÓN 4
        equalized = focus_cap_square(equalized)
        # Paso 6. Redimensionar a 128x128
        resized = resize_image(equalized, size)
        # Paso 7. Filtro Sobel: bordes verticales y horizontales  -> SECCIÓN 3
        gx_norm, gy_norm = canales_de_bordes(resized)
        # Paso 8. Juntar los 3 canales: [gris CLAHE, Sobel X, Sobel Y]
        gray_norm = resized.astype(np.float32) / np.float32(255)
        return np.stack([gray_norm, gx_norm, gy_norm], axis=-1).astype(np.float32)

    # Versión anterior (sin focus_cap): el gris con CLAHE repetido en los 3 canales
    resized = resize_image(equalized, size)
    return np.repeat(resized[..., None], 3, axis=-1).astype(np.float32) / np.float32(255)
