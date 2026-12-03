"""Integración cámara + detector de presencia + CNN en tiempo real (Fase 8).

``RealtimeInspector`` no dibuja ni lee el teclado: procesa un fotograma por
llamada a ``step()`` y devuelve un ``FrameReport``. La ventana de OpenCV
(``scripts/live_inspection.py``) o una futura interfaz gráfica solo muestran
ese reporte, sin cambiar la lógica interna.

Flujo por fotograma::

    fuente (cámara o video) ─► fotograma BGR ─► ROI (copia, sin dibujos)
       ─► PresenceDetector ─► InspectionManager ─(solo si CLASSIFYING)─► TaparroscaClassifier
       ─► InspectionResult ─► SessionManager (registro único) + PerformanceMonitor

Implementación SECUENCIAL (sin hilos): la inferencia medida en la Fase 7 tarda
≈6 ms y solo se ejecuta durante CLASSIFYING, cada ``INFERENCE_INTERVAL_MS``.
Con la ROI vacía no se llama a la red. Así cada score pertenece sin ambigüedad
al fotograma y a la inspección activos, y no hay predicciones tardías.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from software import config
from software import image_processing as ip
from software import inspection_manager as im
from software import inspection_result as ir
from software.camera import CameraError, CameraManager
from software.performance_monitor import PerformanceMonitor
from software.presence_detector import CalibrationError, PresenceDetector, PresenceResult
from software.prediction_stabilizer import PredictionStabilizer
from software.session_manager import SessionError, SessionManager


class RealtimeError(RuntimeError):
    """No se puede iniciar o continuar la inspección automática."""


# ---------------------------------------------------------------------------
# Fuentes de fotogramas
# ---------------------------------------------------------------------------

class CameraSource:
    """Cámara en vivo (CameraManager de la Fase 3). El tiempo es el reloj real."""

    is_live = True

    def __init__(self, camera: CameraManager):
        self.camera = camera

    def open(self) -> None:
        self.camera.open()

    def read(self) -> tuple[np.ndarray | None, float]:
        """Devuelve ``(fotograma o None, tiempo en ms)``. Lanza ``CameraError`` si se desconecta."""
        frame = self.camera.read()
        return frame, time.perf_counter() * 1000.0

    @property
    def finished(self) -> bool:
        return False

    def release(self) -> None:
        self.camera.release()

    def describe(self) -> dict:
        size = self.camera.get_resolution() if self.camera.is_open else None
        return {"mode": "camara_en_vivo", "index": self.camera.index, "backend": self.camera.active_backend,
                "requested": {"size": list(self.camera.requested_size), "fps": self.camera.requested_fps},
                "actual": {"size": list(size) if size else None, "fps": self.camera.get_fps()}}


class VideoSource:
    """Video pregrabado. El tiempo es el del VIDEO (posición del fotograma), no el reloj:
    así los tiempos de presencia y estabilización significan lo mismo que en vivo.
    Los resultados de un video NO son el rendimiento de una línea real."""

    is_live = False

    def __init__(self, path: Path | str, capture_factory=cv2.VideoCapture):
        self.path = Path(path)
        self._factory = capture_factory
        self._capture = None
        self._index = 0
        self._fps = None
        self._finished = False

    def open(self) -> None:
        if not self.path.is_file():
            raise RealtimeError(f"No existe el video: {self.path}")
        self._capture = self._factory(str(self.path))
        if not self._capture.isOpened():
            raise RealtimeError(f"No se pudo abrir el video {self.path.name} (formato o códec no soportado).")
        fps = float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if fps > 0 else 30.0

    def read(self) -> tuple[np.ndarray | None, float]:
        ok, frame = self._capture.read()
        t = self._index * 1000.0 / self._fps
        if not ok or frame is None:
            self._finished = True
            return None, t
        self._index += 1
        return frame, t

    @property
    def finished(self) -> bool:
        return self._finished

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def describe(self) -> dict:
        return {"mode": "video_pregrabado", "file": self.path.name, "fps": self._fps}


# ---------------------------------------------------------------------------
# Inspector
# ---------------------------------------------------------------------------

@dataclass
class FrameReport:
    """Lo que una interfaz necesita para mostrar el estado de un fotograma."""

    frame: np.ndarray | None
    time_ms: float
    roi: ip.Rect | None = None
    presence: PresenceResult | None = None
    state: str = im.WAITING_FOR_CAP
    result: ir.InspectionResult | None = None     # inspección terminada EN ESTE fotograma
    message: str | None = None


class RealtimeInspector:
    """Orquesta fuente, detector, máquina de estados, clasificador, sesión y rendimiento.

    Args:
        source: ``CameraSource`` o ``VideoSource``.
        classifier: ``TaparroscaClassifier`` (Fase 7). ``None`` = modo solo presencia.
        roi_rect: ROI fija ``(x, y, w, h)``; por defecto ``compute_inspection_roi``.
        roi_size_ratio / roi_offset: ROI centrada configurable (por defecto, ``config``).
        threshold_override: umbral EXPERIMENTAL distinto del validado. Queda registrado
            como experimental en la sesión; nunca se presenta como validado.
    """

    def __init__(self, source, classifier=None, detector: PresenceDetector | None = None,
                 session: SessionManager | None = None, monitor: PerformanceMonitor | None = None,
                 stabilizer: PredictionStabilizer | None = None, params: im.InspectionParams | None = None,
                 roi_rect: ip.Rect | None = None, calibration_dir: Path | None = None,
                 roi_size_ratio: float | None = None, roi_offset: tuple[float, float] | None = None,
                 threshold_override: float | None = None):
        if threshold_override is not None and not 0.0 < threshold_override < 1.0:
            raise ValueError("El umbral experimental debe estar en (0, 1).")
        self.source = source
        self.classifier = classifier
        self.detector = detector or PresenceDetector()
        self.session = session
        self.monitor = monitor or PerformanceMonitor()
        self.stabilizer = stabilizer or PredictionStabilizer()
        self.params = params or im.InspectionParams()
        self.roi_rect = roi_rect
        self._default_roi_size = roi_size_ratio is None
        self._default_roi_offset = roi_offset is None
        self.roi_size_ratio = config.ROI_SIZE_RATIO if roi_size_ratio is None else float(roi_size_ratio)
        self.roi_offset = (config.ROI_OFFSET_X, config.ROI_OFFSET_Y) if roi_offset is None else tuple(roi_offset)
        self.threshold_override = threshold_override
        self.calibration_dir = Path(calibration_dir) if calibration_dir is not None else config.CALIBRATION_DIR
        self.manager: im.InspectionManager | None = None
        self.model_info = None
        self.roi: ip.Rect | None = None
        self._frame_shape = None
        self.last_frame: np.ndarray | None = None
        self.running = False
        self.camera_error: str | None = None

    # -- Inicio --------------------------------------------------------------

    def start(self) -> None:
        """Carga el modelo (una vez), verifica que esté entrenado y abre la fuente."""
        threshold = version = None
        classify = None
        if self.classifier is not None:
            from software.model_loader import ModelLoadError
            try:
                self.model_info = self.classifier.load()
            except ModelLoadError as exc:
                raise RealtimeError(f"Modelo no disponible: {exc}") from exc
            if not self.model_info.trained:
                raise RealtimeError("El modelo no está entrenado: no se permite la clasificación operativa.")
            preprocessing = getattr(self.model_info, "preprocessing", None)
            if preprocessing is not None:
                if self._default_roi_size:
                    self.roi_size_ratio = preprocessing.size_ratio
                if self._default_roi_offset:
                    self.roi_offset = (preprocessing.offset_x, preprocessing.offset_y)
            threshold, version = self.model_info.threshold, self.model_info.model_version
            if self.threshold_override is not None:
                threshold = self.threshold_override
            classify = self._classify
        self.manager = im.InspectionManager(
            classify, threshold, version, session_id=self.session.session_id if self.session else None,
            stabilizer=self.stabilizer, params=self.params,
            id_factory=self.session.next_inspection_id if self.session else None,
        )
        try:
            self.source.open()
        except CameraError as exc:
            raise RealtimeError(str(exc)) from exc
        self.running = True

    def attach_session(self, session: SessionManager | None) -> None:
        """Asocia la sesión (creada tras ``start()`` para registrar la configuración real)."""
        self.session = session
        if self.manager is not None and session is not None:
            self.manager.session_id = session.session_id
            self.manager._id_factory = session.next_inspection_id

    def _classify(self, roi_image: np.ndarray):
        """Llama a la red sobre la ROI (ya recortada) y registra los tiempos."""
        if getattr(self.model_info, "preprocessing", None) is not None:
            height, width = roi_image.shape[:2]
            result = self.classifier.predict_array(roi_image, roi=(0, 0, width, height))
        else:
            result = self.classifier.predict_array(roi_image)
        self.monitor.tick("inference")
        self.monitor.add_duration("preprocessing", result.preprocessing_time_ms)
        self.monitor.add_duration("inference", result.inference_time_ms)
        return result

    def _update_roi(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != self._frame_shape:
            self._frame_shape = frame.shape[:2]
            self.roi = ip.compute_inspection_roi(frame.shape, self.roi_size_ratio, self.roi_offset[0],
                                                 self.roi_offset[1], self.roi_rect)
            if self.detector.is_calibrated and self.detector.calibration_info.get("roi") not in (None, list(self.roi)):
                self.detector.reset()          # la calibración era de otra ROI/resolución
            if not self.detector.is_calibrated:
                self.detector.load(self.calibration_dir, self.roi, frame.shape)

    # -- Ciclo ---------------------------------------------------------------

    def step(self) -> FrameReport:
        """Procesa el siguiente fotograma."""
        t0 = time.perf_counter()
        try:
            frame, now = self.source.read()
        except CameraError as exc:
            return self._critical(f"Cámara desconectada: {exc}")
        if frame is None or not ip.is_valid_image(frame):
            self.monitor.tick("dropped")
            state = self.manager.state if self.manager else im.WAITING_FOR_CAP
            return FrameReport(None, now, self.roi, state=state,
                               message="Fin del video." if self.source.finished else "Fotograma vacío descartado.")
        self.monitor.tick("capture")
        self.last_frame = frame
        self._update_roi(frame)
        roi_image = ip.crop_roi(frame, self.roi)          # copia limpia, sin superposiciones
        presence = self.detector.detect(roi_image)
        self.monitor.add_duration("presence", presence.time_ms)
        result = self.manager.update(presence, roi_image, now)
        if result is not None:
            self._record(result)
        self.monitor.add_duration("frame", (time.perf_counter() - t0) * 1000.0)
        return FrameReport(frame, now, self.roi, presence, self.manager.state, result, presence.reason)

    def _record(self, result: ir.InspectionResult) -> None:
        self.monitor.tick("inspection")
        self.monitor.add_duration("inspection", result.inspection_time_ms)
        if self.session is not None:
            try:
                self.session.record(result)
            except SessionError as exc:     # el resultado sigue en pantalla; el fallo queda anotado
                self.session.note_error(str(exc))

    def _critical(self, message: str) -> FrameReport:
        self.camera_error = message
        result = self.manager.halt(message) if self.manager else None
        if result is not None:
            self._record(result)
        if self.session is not None:
            self.session.note_error(message)
        self.running = False
        return FrameReport(None, time.perf_counter() * 1000.0, self.roi, state=im.ERROR,
                           result=result, message=message)

    # -- Controles -----------------------------------------------------------

    def calibrate(self, frames: int | None = None) -> dict:
        """Calibra el fondo con varios fotogramas de la ROI VACÍA y lo guarda."""
        if self.manager is not None and self.manager.is_active:
            raise CalibrationError("Hay una inspección en curso: retire la taparrosca antes de calibrar.")
        n = frames or self.detector.params.calibration_frames
        grabbed = []
        for _ in range(n * 3):                 # tolera lecturas fallidas aisladas
            frame, _t = self.source.read()
            if frame is not None and ip.is_valid_image(frame):
                self._update_roi(frame)
                grabbed.append(ip.crop_roi(frame, self.roi))
                if len(grabbed) >= n:
                    break
        info = self.detector.calibrate(grabbed, self.roi, self._frame_shape)
        try:
            self.detector.save(self.calibration_dir)
        except OSError as exc:
            info["warning"] = f"No se pudo guardar la calibración: {exc}"
        if self.manager is not None:
            self.manager.reset_after_calibration()
        return info

    def toggle_pause(self) -> bool:
        """Pausa o reanuda. Devuelve ``True`` si quedó en pausa."""
        if self.manager.state == im.PAUSED:
            self.manager.resume()
            return False
        result = self.manager.pause(time.perf_counter() * 1000.0)
        if result is not None:
            self._record(result)
        return self.manager.state == im.PAUSED

    def save_evidence(self) -> Path | None:
        """Guarda el último fotograma limpio (sin superposiciones), solo cuando se pide."""
        if self.session is None or self.last_frame is None:
            return None
        last = self.manager.last_result if self.manager else None
        label = f"{last.inspection_id}_{last.status}" if last else "sin_inspeccion"
        return self.session.save_evidence(self.last_frame, label)

    def session_config(self) -> dict:
        """Configuración registrada en ``session_config.json``."""
        from dataclasses import asdict
        info = self.model_info
        return {
            "mode": "clasificacion" if self.classifier is not None else "solo_presencia",
            "model": None if info is None else {"path": info.model_path, "version": info.model_version,
                                                "threshold": (self.threshold_override if self.threshold_override
                                                              is not None else info.threshold),
                                                "validated_threshold": info.threshold,
                                                "threshold_experimental": self.threshold_override is not None,
                                                "status": info.model_status,
                                                "input": [info.input_height, info.input_width, info.input_channels]},
            "source": self.source.describe(),
            "roi": {"rect": list(self.roi) if self.roi else None, "fixed_rect": self.roi_rect,
                    "size_ratio": self.roi_size_ratio, "offset": list(self.roi_offset)},
            "presence": asdict(self.detector.params),
            "inspection": asdict(self.params),
            "stabilizer": {"window": self.stabilizer.window, "strategy": self.stabilizer.strategy,
                           "max_spread": self.stabilizer.max_spread, "min_agreement": self.stabilizer.min_agreement},
        }

    def close(self) -> dict | None:
        """Cierra una inspección en curso como INCOMPLETE, escribe el resumen y libera la fuente."""
        summary = None
        try:
            if self.manager is not None and self.manager.is_active:
                result = self.manager.pause(time.perf_counter() * 1000.0)
                if result is not None:
                    result.error_message = "Sesión cerrada durante la inspección."
                    self._record(result)
            if self.session is not None:
                perf = self.monitor.summary()
                if self.manager is not None:
                    perf["presence_cycles"] = self.manager.presence_cycles
                self.session.close(perf)
                summary = self.session.summary(perf)
        finally:
            self.source.release()
            self.running = False
        return summary
