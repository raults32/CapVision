"""Programa de prueba manual de la cámara (requiere una cámara física).

Ejecutar desde la raíz del proyecto, con el entorno virtual activo:

    python -m scripts.test_camera                 # cámara 0
    python -m scripts.test_camera --camera 1      # otra cámara
    python -m scripts.test_camera --list          # buscar cámaras disponibles
    python -m scripts.test_camera --backend MSMF  # forzar Media Foundation

Controles:
    C           capturar imagen (original y, si la ROI está activa, su recorte)
    R           activar / desactivar la región de inspección (ROI)
    Q o Esc     salir

Nota: las fuentes de OpenCV (Hershey) no admiten acentos ni ñ, por eso los
textos de la ventana se escriben sin ellos.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:  # permite también "python scripts/test_camera.py"
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.camera import (  # noqa: E402
    BACKENDS,
    CameraError,
    CameraManager,
    CaptureSaveError,
    find_available_cameras,
)
from software.image_processing import Rect, compute_centered_roi  # noqa: E402

WINDOW_NAME = "Prueba de camara - Taparroscas"
PROJECT_TITLE = "Seleccion de taparroscas - Prueba de camara"
MESSAGE_SECONDS = 2.5
KEY_ESC = 27

GREEN = (0, 200, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Lee los argumentos de la terminal."""
    parser = argparse.ArgumentParser(description="Prueba de cámara con OpenCV.")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="índice de cámara (0, 1, ...)")
    parser.add_argument("--backend", choices=list(BACKENDS), default=config.CAMERA_BACKEND, help="backend de captura")
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH, help="ancho solicitado")
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT, help="alto solicitado")
    parser.add_argument("--fps", type=int, default=config.CAMERA_FPS, help="FPS solicitados")
    parser.add_argument("--roi-size", type=float, default=config.ROI_SIZE_RATIO, help="tamaño de la ROI (0-1]")
    parser.add_argument("--list", action="store_true", help="listar cámaras disponibles y salir")
    return parser.parse_args(argv)


class FpsMeter:
    """Calcula los FPS reales con un promedio móvil exponencial."""

    def __init__(self) -> None:
        self._last = time.perf_counter()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        elapsed = now - self._last
        self._last = now
        if elapsed > 0:
            current = 1.0 / elapsed
            self.fps = current if self.fps == 0 else 0.9 * self.fps + 0.1 * current
        return self.fps


def draw_overlay(
    view: np.ndarray,
    camera: CameraManager,
    fps: float,
    captures: int,
    roi: Rect | None,
    message: str,
    message_color: tuple[int, int, int],
) -> None:
    """Dibuja la información sobre ``view`` (una COPIA del fotograma)."""
    width, height = camera.get_resolution()
    driver_fps = camera.get_fps()
    lines = [
        (PROJECT_TITLE, WHITE),
        (f"Estado: conectada ({camera.active_backend})", GREEN),
        (f"Camara: {camera.index}", WHITE),
        (f"Resolucion: {width}x{height} (solicitada {camera.requested_size[0]}x{camera.requested_size[1]})", WHITE),
        (f"FPS: {fps:.1f} medidos / {driver_fps:.0f} driver" if driver_fps else f"FPS: {fps:.1f} medidos", WHITE),
        (f"Capturas: {captures}", WHITE),
        (f"ROI: {'activa' if roi else 'inactiva'}", YELLOW if roi else WHITE),
        ("[C] capturar  [R] ROI  [Q/Esc] salir", WHITE),
    ]
    scale = max(0.45, min(view.shape[1] / 1280, 1.2) * 0.6)
    line_h = int(28 * scale / 0.6)
    panel_h = line_h * len(lines) + 10
    panel_w = int(min(view.shape[1], 720 * scale / 0.6))

    # Panel semitransparente para que el texto se lea sobre cualquier fondo.
    panel = view[0:panel_h, 0:panel_w]
    panel[:] = cv2.addWeighted(panel, 0.4, np.zeros_like(panel), 0.6, 0)
    for i, (text, color) in enumerate(lines):
        y = line_h * (i + 1)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    if roi:
        x, y, w, h = roi
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), YELLOW, 2)
        cv2.putText(view, "Region de inspeccion", (x, max(15, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, YELLOW, 1, cv2.LINE_AA)

    if message:
        cv2.putText(view, message, (10, view.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, message_color, 2, cv2.LINE_AA)


def window_closed() -> bool:
    """Detecta si el usuario cerró la ventana con la X."""
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run(args: argparse.Namespace) -> int:
    """Bucle principal de vista previa. Devuelve el código de salida."""
    captures = 0
    roi_enabled = config.ROI_ENABLED_BY_DEFAULT
    message, message_color, message_until = "", WHITE, 0.0
    fps_meter = FpsMeter()

    camera = CameraManager(
        index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.backend,
    )
    try:
        print(f"Abriendo cámara {args.camera} (backend {args.backend})...")
        camera.open()
        width, height = camera.get_resolution()
        print(f"Cámara abierta con {camera.active_backend}: {width}x{height}, FPS driver: {camera.get_fps()}")
        if not camera.resolution_matches_request():
            print(f"AVISO: la cámara no admite {args.width}x{args.height}; se usa {width}x{height}.")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            frame = camera.read()  # lanza CameraError si la cámara se desconecta
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q"), KEY_ESC):
                    break
                continue

            fps = fps_meter.tick()
            roi = compute_centered_roi(frame.shape, args.roi_size) if roi_enabled else None
            if message and time.monotonic() > message_until:
                message = ""

            view = frame.copy()  # las superposiciones se dibujan solo en la copia
            draw_overlay(view, camera, fps, captures, roi, message, message_color)
            cv2.imshow(WINDOW_NAME, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), KEY_ESC) or window_closed():
                break
            if key in (ord("r"), ord("R")):
                roi_enabled = not roi_enabled
            elif key in (ord("c"), ord("C")):
                try:
                    saved = camera.save_capture(frame, roi)  # imagen limpia, sin overlay
                    captures += 1
                    names = ", ".join(p.name for p in saved)
                    print(f"Captura guardada: {names}")
                    message, message_color = f"Guardado: {saved[0].name}", GREEN
                except (CaptureSaveError, ValueError) as exc:
                    print(f"ERROR al guardar: {exc}")
                    message, message_color = "ERROR al guardar (ver terminal)", RED
                message_until = time.monotonic() + MESSAGE_SECONDS

    except CameraError as exc:
        print(f"ERROR de cámara: {exc}")
        return 1
    except KeyboardInterrupt:
        print("Interrumpido por el usuario.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"Cámara liberada. Capturas guardadas en esta sesión: {captures}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0 < args.roi_size <= 1:
        print("ERROR: --roi-size debe estar entre 0 y 1.")
        return 2
    if args.list:
        print("Buscando cámaras (índices 0-4)...")
        found = find_available_cameras(backend=args.backend)
        print(f"Cámaras disponibles: {found}" if found else "No se encontró ninguna cámara.")
        return 0 if found else 1
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
