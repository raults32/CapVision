"""Superposición informativa del resultado sobre una COPIA de la imagen (Fase 7).

La CNN clasifica la imagen completa: no localiza defectos. Por eso solo se
dibuja un marco en el borde de toda la imagen y una franja con el texto; nunca
recuadros que sugieran la ubicación de un defecto.

Colores (``config.DISPLAY_COLORS``): verde = aprobada, rojo = no aprobada,
amarillo = requiere revisión, gris = error o resultado no disponible.
"""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from software import config
from software import image_processing as ip
from software.prediction_result import PredictionResult

STATUS_LABELS = {
    config.STATUS_APPROVED: "APROBADA (TRUE)",
    config.STATUS_REJECTED: "NO APROBADA (FALSE)",
    config.STATUS_REVIEW: "REQUIERE REVISION (no aprobada)",
    config.STATUS_INVALID_IMAGE: "IMAGEN INVALIDA (no aprobada)",
    config.STATUS_MODEL_UNAVAILABLE: "MODELO NO DISPONIBLE",
    config.STATUS_INFERENCE_ERROR: "ERROR DE INFERENCIA",
}


def ascii_text(text: str) -> str:
    """Las fuentes Hershey de OpenCV no tienen acentos: 'revisión' -> 'revision'."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def status_color(status: str) -> tuple[int, int, int]:
    return config.DISPLAY_COLORS.get(status, config.DISPLAY_COLORS["otro"])


def overlay_lines(result: PredictionResult) -> list[str]:
    lines = [STATUS_LABELS.get(result.status, result.status)]
    if result.score_good is not None:
        lines.append(f"Score buena: {result.score_good:.3f}   Umbral: {result.threshold:.3f}")
    if result.inference_time_ms is not None:
        lines.append(f"Inferencia: {result.inference_time_ms:.1f} ms   Total: {result.total_processing_time_ms:.1f} ms")
    if result.error_message:
        lines.append(result.error_message[:70])
    return [ascii_text(line) for line in lines]


def draw_result(image: np.ndarray, result: PredictionResult, max_side: int = config.DISPLAY_MAX_SIDE) -> np.ndarray:
    """Devuelve una copia BGR (reducida si es grande) con marco y franja de texto."""
    ip.validate_image(image)
    canvas = image.copy()
    if canvas.ndim == 2 or canvas.shape[2] == 1:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    elif canvas.shape[2] == 4:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGRA2BGR)
    h, w = canvas.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    color = status_color(result.status)
    h, w = canvas.shape[:2]
    thickness = max(4, min(h, w) // 60)

    # Franja de texto ENCIMA de la imagen (no tapa la taparrosca).
    lines = overlay_lines(result)
    font_scale = max(0.45, min(0.9, w / 900))
    line_h = int(28 * font_scale / 0.7)
    band = np.full((line_h * len(lines) + 12 + thickness, w, 3), 25, np.uint8)
    for i, text in enumerate(lines):
        y = thickness + 4 + line_h * (i + 1) - line_h // 4
        cv2.putText(band, text, (thickness + 6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * (1.1 if i == 0 else 0.9), color if i == 0 else (235, 235, 235),
                    2 if i == 0 else 1, cv2.LINE_AA)
    canvas = np.vstack([band, canvas])
    cv2.rectangle(canvas, (0, 0), (w - 1, canvas.shape[0] - 1), color, thickness)   # marco de TODA la imagen
    return canvas


def show_result(image: np.ndarray, result: PredictionResult, title: str = "Taparrosca - resultado") -> None:
    """Muestra la copia anotada en una ventana de OpenCV hasta pulsar una tecla o cerrarla."""
    canvas = draw_result(image, result)
    title = ascii_text(title)
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(title, canvas)
    try:
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            if cv2.waitKey(100) != -1:
                break
    finally:
        cv2.destroyAllWindows()
