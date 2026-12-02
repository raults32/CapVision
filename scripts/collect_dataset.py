"""Recolección de imágenes etiquetadas con la cámara (requiere cámara física).

Ejecutar desde la raíz del proyecto, con el entorno virtual activo:

    python -m scripts.collect_dataset --lot lote_01
    python -m scripts.collect_dataset --camera 1 --backend MSMF

Controles:
    B           capturar la taparrosca actual como BUENA (clase 1)
    M           capturar la taparrosca actual como MALA  (clase 0)
    1-8         tipo de defecto para las siguientes capturas MALAS
    N           registrar una NUEVA taparrosca física (nuevo cap_id)
    R           activar / desactivar la región de inspección (ROI)
    U           deshacer la última captura de esta sesión (pide confirmación)
    Q o Esc     salir

Cada captura guarda el fotograma COMPLETO y limpio (sin textos ni recuadros)
en dataset/buenas o dataset/malas, y registra en images.csv la etiqueta, el
cap_id, el lote, el tipo de defecto y las coordenadas de la ROI.
Las fuentes de OpenCV no admiten acentos, por eso la ventana no los usa.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.camera import BACKENDS, CameraError, CameraManager  # noqa: E402
from software.dataset_manager import DatasetError, DatasetManager, validate_identifier  # noqa: E402
from software.image_processing import compute_centered_roi  # noqa: E402

WINDOW_NAME = "Recoleccion de dataset - Taparroscas"
KEY_ESC = 27
MESSAGE_SECONDS = 3.0

GREEN = (0, 200, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)

# Teclas 1-8 -> tipo de defecto (en el orden de config.DEFECT_TYPES).
DEFECT_KEYS = {ord(str(i + 1)): code for i, code in enumerate(config.DEFECT_TYPES)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recolección de imágenes etiquetadas con la cámara.")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="índice de cámara")
    parser.add_argument("--backend", choices=list(BACKENDS), default=config.CAMERA_BACKEND)
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT)
    parser.add_argument("--roi-size", type=float, default=config.ROI_SIZE_RATIO)
    parser.add_argument("--lot", default=config.PENDING_ID, help="identificador del lote (p. ej. lote_01)")
    parser.add_argument("--cap", default=None, help="cap_id inicial (por defecto, una taparrosca nueva)")
    parser.add_argument("--defect", choices=list(config.DEFECT_TYPES), default="sin_determinar",
                        help="tipo de defecto inicial para las capturas malas")
    parser.add_argument("--notes", default="", help="nota que se guarda con cada captura de la sesión")
    return parser.parse_args(argv)


class CollectorState:
    """Estado de la sesión de recolección (contadores, taparrosca actual, mensajes)."""

    def __init__(self, manager: DatasetManager, cap_id: str, lot_id: str, defect: str, roi_ratio: float) -> None:
        self.manager = manager
        self.cap_id = cap_id
        self.lot_id = lot_id
        self.defect = defect
        self.roi_ratio = roi_ratio
        self.roi_enabled = config.ROI_ENABLED_BY_DEFAULT
        self.session: list[dict] = []          # capturas de esta sesión (para deshacer)
        self.confirm_undo = False
        self.last_saved = "-"
        self.message = ""
        self.message_color = WHITE
        self.message_until = 0.0

    def notify(self, text: str, color: tuple[int, int, int]) -> None:
        print(text)
        self.message, self.message_color = text, color
        self.message_until = time.monotonic() + MESSAGE_SECONDS

    def counts(self) -> dict[str, int]:
        stats = self.manager.stats()
        return {"total": stats["total_images"], **stats["images_by_label"]}

    def cap_photos(self) -> int:
        return sum(1 for r in self.manager.records if r["cap_id"] == self.cap_id)

    def capture(self, frame: np.ndarray, label: str, notes: str) -> None:
        """Guarda el fotograma limpio con la etiqueta indicada."""
        roi = compute_centered_roi(frame.shape, self.roi_ratio) if self.roi_enabled else None
        defect = self.defect if label == "malas" else None
        try:
            record = self.manager.save_frame(frame, label, self.cap_id, self.lot_id, defect, notes, roi)
        except (DatasetError, ValueError) as exc:
            self.notify(f"NO GUARDADA: {exc}", RED if label == "malas" else YELLOW)
            return
        self.session.append(record)
        self.last_saved = record["filename"]
        color = GREEN if label == "buenas" else RED
        self.notify(f"{label.upper()} guardada ({self.cap_id}): {record['filename']}", color)

    def new_cap(self) -> None:
        if self.cap_photos() == 0:
            self.notify(f"{self.cap_id} aun no tiene fotos; se sigue usando.", YELLOW)
            return
        self.cap_id = self.manager.next_cap_id()
        self.notify(f"Nueva taparrosca fisica: {self.cap_id}", YELLOW)

    def undo(self) -> None:
        """Elimina la última captura de ESTA sesión (archivo y metadatos)."""
        if not self.session:
            self.notify("No hay capturas de esta sesion para deshacer.", YELLOW)
            return
        record = self.session[-1]
        try:
            self.manager.delete_image(record["image_id"])
        except (DatasetError, KeyError) as exc:
            self.notify(f"No se pudo deshacer: {exc}", RED)
            return
        self.session.pop()
        self.last_saved = self.session[-1]["filename"] if self.session else "-"
        self.notify(f"Captura eliminada: {record['filename']}", YELLOW)


def draw_overlay(view: np.ndarray, camera: CameraManager, state: CollectorState, fps: float) -> None:
    """Dibuja el panel informativo sobre una COPIA del fotograma."""
    counts = state.counts()
    width, height = camera.get_resolution()
    lines = [
        ("Recoleccion de dataset - Taparroscas", WHITE),
        (f"Camara {camera.index}: conectada ({camera.active_backend}) {width}x{height} {fps:.0f} FPS", GREEN),
        (f"Total: {counts['total']}   Buenas: {counts['buenas']}   Malas: {counts['malas']}", WHITE),
        (f"Tapa actual: {state.cap_id} ({state.cap_photos()} fotos)   Lote: {state.lot_id}", YELLOW),
        (f"Defecto para malas: {state.defect}", WHITE),
        (f"Capturas de la sesion: {len(state.session)}   Ultima: {state.last_saved}", WHITE),
        (f"ROI: {'activa' if state.roi_enabled else 'inactiva'}", YELLOW if state.roi_enabled else WHITE),
        ("[B] buena [M] mala [1-8] defecto [N] nueva tapa", WHITE),
        ("[R] ROI [U] deshacer [Q/Esc] salir", WHITE),
    ]
    scale = max(0.45, min(view.shape[1] / 1280, 1.2) * 0.55)
    line_h = int(26 * scale / 0.55)
    panel_h = min(view.shape[0], line_h * len(lines) + 10)
    panel_w = int(min(view.shape[1], 760 * scale / 0.55))
    panel = view[0:panel_h, 0:panel_w]
    panel[:] = (panel * 0.35).astype(np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(view, text, (10, line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    if state.roi_enabled:
        x, y, w, h = compute_centered_roi(view.shape, state.roi_ratio)
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), YELLOW, 2)

    message = state.message if time.monotonic() < state.message_until else ""
    if state.confirm_undo:
        message, color = "Deshacer ultima captura? U = confirmar, otra tecla = cancelar", YELLOW
    else:
        color = state.message_color
    if message:
        # Los nombres de archivo y textos son ASCII; se eliminan acentos por seguridad.
        safe = message.encode("ascii", "replace").decode()
        cv2.putText(view, safe, (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def handle_key(key: int, frame: np.ndarray, state: CollectorState, notes: str) -> bool:
    """Procesa una tecla. Devuelve ``False`` si hay que salir."""
    if key == 255:  # sin tecla
        return True
    if state.confirm_undo:
        state.confirm_undo = False
        if key in (ord("u"), ord("U")):
            state.undo()
        else:
            state.notify("Deshacer cancelado.", WHITE)
        return True
    if key in (ord("q"), ord("Q"), KEY_ESC):
        return False
    if key in (ord("b"), ord("B")):
        state.capture(frame, "buenas", notes)
    elif key in (ord("m"), ord("M")):
        state.capture(frame, "malas", notes)
    elif key in (ord("n"), ord("N")):
        state.new_cap()
    elif key in (ord("r"), ord("R")):
        state.roi_enabled = not state.roi_enabled
    elif key in (ord("u"), ord("U")):
        state.confirm_undo = True
    elif key in DEFECT_KEYS:
        state.defect = DEFECT_KEYS[key]
        state.notify(f"Defecto para malas: {state.defect}", WHITE)
    return True


def run(args: argparse.Namespace) -> int:
    manager = DatasetManager()
    manager.ensure_structure()
    cap_id = validate_identifier(args.cap, "cap_id") if args.cap else manager.next_cap_id()
    state = CollectorState(manager, cap_id, validate_identifier(args.lot, "lot_id"), args.defect, args.roi_size)

    camera = CameraManager(index=args.camera, width=args.width, height=args.height, backend=args.backend)
    last_tick, fps = time.perf_counter(), 0.0
    try:
        print(f"Abriendo cámara {args.camera}...")
        camera.open()
        print(f"Cámara abierta ({camera.active_backend}). Taparrosca inicial: {state.cap_id}, lote: {state.lot_id}")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            frame = camera.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q"), KEY_ESC):
                    break
                continue
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1 / (now - last_tick)) if fps else 1 / max(now - last_tick, 1e-6)
            last_tick = now

            view = frame.copy()                       # el original se guarda sin superposiciones
            draw_overlay(view, camera, state, fps)
            cv2.imshow(WINDOW_NAME, view)
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed or not handle_key(key, frame, state, args.notes):
                break
    except CameraError as exc:
        print(f"ERROR de cámara: {exc}")
        return 1
    except DatasetError as exc:
        print(f"ERROR del dataset: {exc}")
        return 1
    except KeyboardInterrupt:
        print("Interrumpido por el usuario.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        counts = state.counts()
        print(f"Sesión terminada: {len(state.session)} captura(s). Dataset: {counts['total']} imágenes "
              f"({counts['buenas']} buenas, {counts['malas']} malas).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0 < args.roi_size <= 1:
        print("ERROR: --roi-size debe estar entre 0 y 1.")
        return 2
    try:
        return run(args)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
