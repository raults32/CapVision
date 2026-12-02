"""Adquisición de video e imágenes mediante OpenCV.

Este módulo NO abre ventanas ni la cámara al importarse: solo define
``CameraManager`` y funciones de guardado. La visualización en vivo está en
``scripts/test_camera.py`` y, más adelante, en la interfaz gráfica.

Uso típico::

    from software.camera import CameraManager

    with CameraManager(index=0) as camera:
        camera.open()
        frame = camera.read()          # arreglo NumPy BGR o None
        camera.save_capture(frame)     # guarda en captures/
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from software import config
from software.image_processing import Rect, crop_roi, is_valid_image, validate_image

logger = logging.getLogger(__name__)

# Nombre de backend -> constante de OpenCV.
BACKENDS: dict[str, int] = {
    "DSHOW": cv2.CAP_DSHOW,   # DirectShow
    "MSMF": cv2.CAP_MSMF,     # Media Foundation
    "ANY": cv2.CAP_ANY,       # selección automática de OpenCV
}

# Lecturas de prueba al abrir: algunas cámaras "abren" pero no entregan imagen
# (por ejemplo, cuando otra aplicación ya las está usando).
_OPEN_TEST_READS = 5

OPEN_ERROR_HELP = (
    "Posibles causas: la cámara no está conectada, el índice es incorrecto, "
    "otra aplicación (Zoom, Teams, la app Cámara, el navegador) la está usando, "
    "o Windows bloquea el acceso en Configuración > Privacidad y seguridad > Cámara "
    "(activa 'Permitir que las aplicaciones de escritorio accedan a la cámara')."
)


class CameraError(RuntimeError):
    """Error de la cámara: no disponible, ocupada, desconectada o sin imagen."""


class CaptureSaveError(OSError):
    """Error al guardar una captura en disco."""


# ---------------------------------------------------------------------------
# Guardado de capturas
# ---------------------------------------------------------------------------

def build_capture_stem(
    directory: Path,
    prefix: str = config.CAPTURE_PREFIX,
    extension: str = config.CAPTURE_FORMAT,
    now: datetime | None = None,
) -> str:
    """Genera un nombre base único: ``captura_AAAAMMDD_HHMMSS[_NN]``.

    Si ya existe un archivo con ese nombre (o su variante ``_roi``), se añade
    un sufijo numérico para no sobrescribir capturas tomadas en el mismo segundo.
    """
    now = now or datetime.now()
    base = f"{prefix}_{now:%Y%m%d_%H%M%S}"
    stem, counter = base, 1
    while (directory / f"{stem}.{extension}").exists() or (directory / f"{stem}_roi.{extension}").exists():
        stem = f"{base}_{counter:02d}"
        counter += 1
    return stem


def save_image(
    image: np.ndarray,
    path: Path,
    jpeg_quality: int = config.CAPTURE_JPEG_QUALITY,
) -> Path:
    """Guarda ``image`` en ``path`` sin modificar sus píxeles y verifica el archivo.

    Se usa ``cv2.imencode`` + ``Path.write_bytes`` en lugar de ``cv2.imwrite``
    porque ``imwrite`` falla en Windows con rutas que contienen acentos o ñ.
    No sobrescribe archivos existentes.
    """
    validate_image(image)
    path = Path(path)
    if path.exists():
        raise CaptureSaveError(f"El archivo ya existe y no se sobrescribirá: {path}")

    extension = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if extension in (".jpg", ".jpeg") else []
    ok, buffer = cv2.imencode(extension, image, params)
    if not ok:
        raise CaptureSaveError(f"OpenCV no pudo codificar la imagen en formato {extension}.")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffer.tobytes())
    except OSError as exc:
        raise CaptureSaveError(f"No se pudo guardar la imagen en {path}: {exc}") from exc

    if not path.is_file() or path.stat().st_size == 0:
        raise CaptureSaveError(f"La imagen no se guardó correctamente: {path}")
    return path


# ---------------------------------------------------------------------------
# Gestor de cámara
# ---------------------------------------------------------------------------

class CameraManager:
    """Gestiona una cámara de OpenCV: apertura, configuración, lectura y guardado.

    La cámara no se abre en el constructor; hay que llamar a ``open()``.
    Puede usarse como administrador de contexto (``with``) para garantizar que
    el dispositivo se libere incluso si ocurre una excepción.

    Args:
        index: índice del dispositivo (0 = primera cámara).
        width, height, fps: valores SOLICITADOS; consulte los reales con
            ``get_resolution()`` y ``get_fps()``.
        backend: backend principal ("DSHOW", "MSMF" o "ANY").
        fallback_backends: backends alternativos que se prueban en orden.
        capture_factory: función que crea el objeto de captura. Por defecto
            ``cv2.VideoCapture``; las pruebas la sustituyen por un simulador.
    """

    def __init__(
        self,
        index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
        backend: str = config.CAMERA_BACKEND,
        fallback_backends: tuple[str, ...] = config.CAMERA_FALLBACK_BACKENDS,
        fourcc: str | None = config.CAMERA_FOURCC,
        max_read_failures: int = config.CAMERA_MAX_READ_FAILURES,
        capture_factory: Callable[[int, int], object] = cv2.VideoCapture,
    ) -> None:
        if index < 0:
            raise ValueError("El índice de cámara no puede ser negativo.")
        for name in (backend, *fallback_backends):
            if name.upper() not in BACKENDS:
                raise ValueError(f"Backend desconocido: {name}. Opciones: {', '.join(BACKENDS)}.")

        self.index = index
        self.requested_size = (width, height)
        self.requested_fps = fps
        self.backend = backend.upper()
        self.fallback_backends = tuple(b.upper() for b in fallback_backends)
        self.fourcc = fourcc
        self.max_read_failures = max_read_failures
        self._factory = capture_factory

        self._capture = None
        self.active_backend: str | None = None
        self._last_frame: np.ndarray | None = None
        self._failures = 0

    # --- Apertura y cierre -------------------------------------------------

    @property
    def is_open(self) -> bool:
        """``True`` si la cámara está abierta y lista para leer."""
        return self._capture is not None and bool(self._capture.isOpened())

    def _backend_order(self) -> list[str]:
        """Backend principal seguido de los alternativos, sin repetidos."""
        return list(dict.fromkeys((self.backend, *self.fallback_backends)))

    def open(self) -> None:
        """Abre la cámara probando los backends configurados en orden.

        Un backend se considera válido solo si entrega al menos un fotograma.

        Raises:
            CameraError: si ningún backend logra obtener imagen.
        """
        self.release()
        intentos = []
        for name in self._backend_order():
            capture = None
            try:
                capture = self._factory(self.index, BACKENDS[name])
                if not capture.isOpened():
                    intentos.append(f"{name}: no se pudo abrir")
                    capture.release()
                    continue
                self._configure(capture)
                frame = self._first_frame(capture)
                if frame is None:
                    intentos.append(f"{name}: abrió pero no entregó imagen")
                    capture.release()
                    continue
            except cv2.error as exc:
                intentos.append(f"{name}: error de OpenCV ({exc})")
                if capture is not None:
                    capture.release()
                continue

            self._capture = capture
            self.active_backend = name
            self._last_frame = frame
            self._failures = 0
            logger.info("Cámara %s abierta con backend %s", self.index, name)
            return

        raise CameraError(
            f"No se pudo abrir la cámara con índice {self.index} "
            f"({'; '.join(intentos)}). {OPEN_ERROR_HELP}"
        )

    def _configure(self, capture) -> None:
        """Solicita códec, resolución y FPS. La cámara puede ignorarlos."""
        if self.fourcc:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        width, height = self.requested_size
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, self.requested_fps)

    @staticmethod
    def _first_frame(capture) -> np.ndarray | None:
        """Intenta leer un fotograma válido; las cámaras suelen tardar en arrancar."""
        for _ in range(_OPEN_TEST_READS):
            ok, frame = capture.read()
            if ok and is_valid_image(frame):
                return frame
        return None

    def release(self) -> None:
        """Libera la cámara. Es seguro llamarla varias veces."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
                self.active_backend = None
                logger.info("Cámara %s liberada", self.index)

    def __enter__(self) -> "CameraManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def __del__(self) -> None:  # respaldo si el usuario olvida liberar
        try:
            self.release()
        except Exception:
            pass

    # --- Selección de dispositivo -----------------------------------------

    def set_camera_index(self, index: int) -> None:
        """Cambia el dispositivo. Si la cámara estaba abierta, abre la nueva."""
        if index < 0:
            raise ValueError("El índice de cámara no puede ser negativo.")
        was_open = self.is_open
        self.release()
        self.index = index
        self._last_frame = None
        if was_open:
            self.open()

    def is_available(self) -> bool:
        """Comprueba si la cámara actual puede abrirse y entregar imagen."""
        if self.is_open:
            return True
        try:
            self.open()
        except CameraError:
            return False
        self.release()
        return True

    # --- Configuración y consulta -----------------------------------------

    def set_resolution(self, width: int, height: int) -> tuple[int, int]:
        """Solicita una nueva resolución y devuelve la resolución REAL obtenida."""
        if width <= 0 or height <= 0:
            raise ValueError("La resolución debe ser positiva.")
        self.requested_size = (width, height)
        if self.is_open:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._last_frame = None
            self.read()  # el tamaño real se toma del siguiente fotograma
        return self.get_resolution()

    def get_resolution(self) -> tuple[int, int]:
        """Resolución real (ancho, alto). Se toma del último fotograma si existe."""
        if self._last_frame is not None:
            return int(self._last_frame.shape[1]), int(self._last_frame.shape[0])
        if self.is_open:
            return (
                int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        return 0, 0

    def resolution_matches_request(self) -> bool:
        """``False`` si la cámara no aceptó la resolución solicitada."""
        return self.get_resolution() == tuple(self.requested_size)

    def get_fps(self) -> float | None:
        """FPS reportados por el controlador, o ``None`` si no los informa."""
        if not self.is_open:
            return None
        fps = float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 0 else None

    # --- Lectura ------------------------------------------------------------

    def read(self) -> np.ndarray | None:
        """Lee el siguiente fotograma (BGR).

        Devuelve ``None`` si una lectura aislada falla. Tras
        ``max_read_failures`` fallos consecutivos se libera la cámara y se
        lanza ``CameraError`` (desconexión probable).
        """
        if not self.is_open:
            raise CameraError("La cámara no está abierta. Llama a open() primero.")
        try:
            ok, frame = self._capture.read()
        except cv2.error as exc:
            ok, frame = False, None
            logger.warning("Error de OpenCV al leer: %s", exc)

        if ok and is_valid_image(frame):
            self._failures = 0
            self._last_frame = frame
            return frame

        self._failures += 1
        if self._failures >= self.max_read_failures:
            self.release()
            raise CameraError(
                f"La cámara {self.index} dejó de entregar imágenes "
                f"({self._failures} lecturas fallidas seguidas). "
                "Revisa que siga conectada y que ninguna otra aplicación la use."
            )
        return None

    @property
    def current_frame(self) -> np.ndarray | None:
        """Copia del último fotograma válido (``None`` si aún no hay)."""
        return None if self._last_frame is None else self._last_frame.copy()

    # --- Guardado -------------------------------------------------------------

    def save_capture(
        self,
        frame: np.ndarray | None = None,
        roi: Rect | None = None,
        directory: Path = config.CAPTURES_DIR,
    ) -> list[Path]:
        """Guarda el fotograma original y, si se indica ``roi``, su recorte.

        El fotograma debe ser la imagen limpia de la cámara (sin textos ni
        recuadros). Devuelve la lista de archivos guardados.
        """
        frame = self.current_frame if frame is None else frame
        validate_image(frame)
        directory = Path(directory)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CaptureSaveError(f"No se pudo crear la carpeta {directory}: {exc}") from exc

        extension = config.CAPTURE_FORMAT
        stem = build_capture_stem(directory, extension=extension)
        saved = [save_image(frame, directory / f"{stem}.{extension}")]
        if roi is not None:
            saved.append(save_image(crop_roi(frame, roi), directory / f"{stem}_roi.{extension}"))
        return saved


def find_available_cameras(max_index: int = 5, backend: str = config.CAMERA_BACKEND) -> list[int]:
    """Devuelve los índices de cámara (0..max_index-1) que entregan imagen."""
    available = []
    for index in range(max_index):
        manager = CameraManager(index=index, backend=backend, fallback_backends=())
        if manager.is_available():
            available.append(index)
    return available
