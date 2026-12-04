"""Detección de presencia de una taparrosca en la ROI mediante OpenCV (Fase 8).

La CNN solo sabe distinguir tapas buenas de malas: con la ROI vacía también
produciría un score. Por eso, ANTES de clasificar, este módulo decide si hay
un objeto en la región de inspección comparándola con un fondo vacío calibrado:

    ROI (BGR) ─► gris ─► reducción ─► suavizado ─► compensación de brillo
       ─► |ROI − fondo| ─► umbral ─► apertura/cierre morfológico ─► contornos
       ─► área, número de objetos, distancia al borde ─► estado

Estados:
    SIN_CALIBRAR        no hay fondo de referencia: no se inspecciona.
    ROI_VACIA           nada distinto del fondo.
    POSIBLE_TAPA        algo pequeño o tocando el borde de la ROI (entrando/saliendo).
    TAPA_PRESENTE       un objeto del tamaño esperado, dentro de la ROI.
    PRESENCIA_AMBIGUA   casi toda la ROI cambió (luz, cámara movida, mano encima).
    MULTIPLES_OBJETOS   dos o más objetos grandes separados.

Limitaciones (ver docs/tiempo_real.md): detecta "algo distinto del fondo del
tamaño de una tapa", NO reconoce que sea una taparrosca. No depende de la
circularidad (una tapa deformada sigue siendo presencia). Supone cámara fija,
fondo uniforme e iluminación estable; si cambian, hay que recalibrar (tecla F).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from software import config
from software import image_processing as ip

UNCALIBRATED = "SIN_CALIBRAR"
EMPTY = "ROI_VACIA"
POSSIBLE = "POSIBLE_TAPA"
PRESENT = "TAPA_PRESENTE"
AMBIGUOUS = "PRESENCIA_AMBIGUA"
MULTIPLE = "MULTIPLES_OBJETOS"
PRESENCE_STATES = (UNCALIBRATED, EMPTY, POSSIBLE, PRESENT, AMBIGUOUS, MULTIPLE)


class CalibrationError(RuntimeError):
    """No se pudo obtener un fondo de referencia confiable."""


@dataclass
class PresenceParams:
    """Parámetros de segmentación (todos configurables; valores iniciales PROVISIONALES)."""

    analysis_size: int = config.PRESENCE_ANALYSIS_SIZE
    blur_kernel: int = config.PRESENCE_BLUR_KERNEL
    diff_threshold: int = config.PRESENCE_DIFF_THRESHOLD
    morph_kernel: int = config.PRESENCE_MORPH_KERNEL
    min_area_ratio: float = config.PRESENCE_MIN_AREA_RATIO
    possible_area_ratio: float = config.PRESENCE_POSSIBLE_AREA_RATIO
    max_area_ratio: float = config.PRESENCE_MAX_AREA_RATIO
    edge_margin: float = config.PRESENCE_EDGE_MARGIN
    max_global_change: float = config.PRESENCE_MAX_GLOBAL_CHANGE
    calibration_frames: int = config.PRESENCE_CALIBRATION_FRAMES
    calibration_max_noise: float = config.PRESENCE_CALIBRATION_MAX_NOISE

    def __post_init__(self) -> None:
        if not 0 < self.possible_area_ratio <= self.min_area_ratio < self.max_area_ratio <= 1:
            raise ValueError("Se requiere 0 < posible <= mínimo < máximo <= 1 en las áreas de presencia.")
        if not 0 < self.diff_threshold < 255 or self.analysis_size < 32:
            raise ValueError("Umbral de diferencia o tamaño de análisis inválido.")


@dataclass
class PresenceResult:
    """Resultado de analizar una ROI. ``centroid`` y ``bbox`` están en fracciones de la ROI."""

    state: str
    changed_ratio: float = 0.0              # fracción de la ROI distinta del fondo
    object_area_ratio: float = 0.0          # área del objeto mayor / área de la ROI
    objects: int = 0                        # objetos significativos (>= área "posible")
    centroid: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] | None = None
    brightness_gain: float = 1.0            # compensación de brillo aplicada
    reason: str = ""
    time_ms: float = 0.0

    @property
    def is_present(self) -> bool:
        return self.state == PRESENT

    @property
    def is_empty(self) -> bool:
        return self.state == EMPTY


def _odd(k: int) -> int:
    return max(1, int(k) | 1)


class PresenceDetector:
    """Detector por diferencia con el fondo. Ver el docstring del módulo."""

    def __init__(self, params: PresenceParams | None = None):
        self.params = params or PresenceParams()
        self.background: np.ndarray | None = None      # gris float32 (analysis_size x analysis_size)
        self.background_ring: float | None = None      # mediana del borde (referencia de brillo)
        self.calibration_info: dict = {}

    # -- Preparación --------------------------------------------------------

    def _gray(self, roi_image: np.ndarray) -> np.ndarray:
        ip.validate_image(roi_image)
        image = roi_image
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        side = self.params.analysis_size
        gray = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA)
        k = _odd(self.params.blur_kernel)
        return cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32)

    def _ring_mask(self) -> np.ndarray:
        """Franja exterior (8 %) de la ROI: con una tapa bien colocada debería ser fondo."""
        side = self.params.analysis_size
        band = max(2, int(side * 0.08))
        mask = np.ones((side, side), bool)
        mask[band:-band, band:-band] = False
        return mask

    # -- Calibración --------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        return self.background is not None

    def calibrate(self, roi_frames: list[np.ndarray], roi: ip.Rect | None = None,
                  frame_shape: tuple[int, ...] | None = None) -> dict:
        """Calcula el fondo con la mediana de varios fotogramas de la ROI VACÍA.

        Rechaza la calibración si hay pocos fotogramas o si cambian demasiado
        entre sí (movimiento, una mano o una tapa pasando).
        """
        n = self.params.calibration_frames
        if len(roi_frames) < max(3, n // 2):
            raise CalibrationError(f"Se necesitan al menos {max(3, n // 2)} fotogramas; se recibieron {len(roi_frames)}.")
        # CALIBRAR EL FONDO: mediana de varias fotos de la caja vacía = "así se ve sin tapa"
        grays = np.stack([self._gray(f) for f in roi_frames])
        background = np.median(grays, axis=0).astype(np.float32)
        noise = float(np.mean(np.abs(grays - background)))
        if noise > self.params.calibration_max_noise:
            raise CalibrationError(
                f"La escena cambió durante la calibración (variación media {noise:.1f} > "
                f"{self.params.calibration_max_noise}). Deje la ROI vacía y quieta, y repita (tecla F)."
            )
        self.background = background
        self.background_ring = float(np.median(background[self._ring_mask()]))
        self.calibration_info = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "frames": len(roi_frames),
            "noise": noise,
            "roi": list(roi) if roi is not None else None,
            "frame_shape": list(frame_shape[:2]) if frame_shape is not None else None,
            "params": asdict(self.params),
        }
        return self.calibration_info

    def save(self, folder: Path = config.CALIBRATION_DIR) -> Path:
        """Guarda el fondo (PNG) y su configuración (JSON)."""
        if not self.is_calibrated:
            raise CalibrationError("No hay calibración que guardar.")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        ok, buffer = cv2.imencode(".png", np.clip(self.background, 0, 255).astype(np.uint8))
        if not ok:
            raise CalibrationError("No se pudo codificar el fondo.")
        (folder / "background.png").write_bytes(buffer.tobytes())
        path = folder / "calibration.json"
        path.write_text(json.dumps(self.calibration_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def load(self, folder: Path = config.CALIBRATION_DIR, roi: ip.Rect | None = None,
             frame_shape: tuple[int, ...] | None = None) -> bool:
        """Carga una calibración previa si corresponde a la misma ROI y resolución."""
        folder = Path(folder)
        try:
            info = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
            data = np.frombuffer((folder / "background.png").read_bytes(), np.uint8)
        except (OSError, json.JSONDecodeError):
            return False
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        side = self.params.analysis_size
        if image is None or image.shape != (side, side):
            return False
        if roi is not None and info.get("roi") not in (None, list(roi)):
            return False
        if frame_shape is not None and info.get("frame_shape") not in (None, list(frame_shape[:2])):
            return False
        self.background = image.astype(np.float32)
        self.background_ring = float(np.median(self.background[self._ring_mask()]))
        self.calibration_info = info
        return True

    def reset(self) -> None:
        self.background = None
        self.background_ring = None
        self.calibration_info = {}

    # -- Detección ------------------------------------------------------------

    def detect(self, roi_image: np.ndarray) -> PresenceResult:
        """Analiza la ROI (BGR o gris, sin superposiciones) y devuelve su estado de presencia."""
        start = time.perf_counter()
        if not self.is_calibrated:
            return PresenceResult(UNCALIBRATED, reason="Fondo sin calibrar: pulse F con la ROI vacía.")
        p = self.params
        gray = self._gray(roi_image)
        ring = self._ring_mask()
        frame_ring = float(np.median(gray[ring]))
        gain = float(np.clip(self.background_ring / frame_ring, 0.5, 2.0)) if frame_ring > 1 else 1.0
        # SUSTRACCIÓN DE FONDO: lo que cambió respecto a la caja vacía es la tapa
        diff = np.abs(gray * gain - self.background)
        mask = (diff > p.diff_threshold).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(p.morph_kernel), _odd(p.morph_kernel)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

        total = float(mask.size)
        changed = float(np.count_nonzero(mask)) / total
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = sorted(((cv2.contourArea(c), c) for c in contours), key=lambda t: t[0], reverse=True)
        significant = [(a, c) for a, c in areas if a / total >= p.possible_area_ratio]
        result = PresenceResult(EMPTY, changed_ratio=changed, objects=len(significant), brightness_gain=gain)

        if changed >= p.max_global_change:
            result.state = AMBIGUOUS
            result.reason = "Casi toda la ROI cambió: posible cambio de iluminación o cámara movida; recalibre."
        elif not significant:
            result.reason = "ROI vacía."
        else:
            area, contour = significant[0]
            side = mask.shape[0]
            x, y, w, h = cv2.boundingRect(contour)
            m = cv2.moments(contour)
            cx, cy = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (x + w / 2, y + h / 2)
            result.object_area_ratio = area / total
            result.centroid = (cx / side, cy / side)
            result.bbox = (x / side, y / side, w / side, h / side)
            margin = p.edge_margin * side
            touches_edge = x < margin or y < margin or x + w > side - margin or y + h > side - margin
            big = [a for a, _ in significant if a / total >= p.min_area_ratio]
            if len(big) >= 2:
                result.state, result.reason = MULTIPLE, f"{len(big)} objetos separados en la ROI: pase las tapas de una en una."
            elif result.object_area_ratio > p.max_area_ratio:
                result.state, result.reason = AMBIGUOUS, "El objeto ocupa casi toda la ROI."
            elif result.object_area_ratio < p.min_area_ratio:
                result.state, result.reason = POSSIBLE, "Objeto pequeño: posible tapa entrando, sombra o suciedad."
            elif touches_edge:
                result.state, result.reason = POSSIBLE, "El objeto toca el borde de la ROI: centre la tapa (no se recortan bordes)."
            else:
                result.state, result.reason = PRESENT, "Objeto del tamaño esperado dentro de la ROI."
        result.time_ms = (time.perf_counter() - start) * 1000.0
        return result
