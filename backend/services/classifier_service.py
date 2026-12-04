"""Servicios del backend: modelo, decodificación de imágenes y sesiones de inspección.

Reutiliza directamente los módulos de las fases 7 y 8:

- ``TaparroscaClassifier`` (Fase 7): mismo preprocesamiento que el entrenamiento
  (ROI, cuadrado con padding, tamaño de entrada de los metadatos, BGR→RGB,
  ``float32`` sin normalizar: la capa ``Rescaling`` del modelo normaliza UNA vez),
  sin augmentation y con ``predict_on_batch`` (no modifica pesos).
- ``PresenceDetector``, ``InspectionManager`` y ``PredictionStabilizer`` (Fase 8):
  la fuente de imágenes ya no es ``cv2.VideoCapture`` sino los JPEG que envía el
  navegador; cada celular tiene su propia sesión (fondo, ventana de predicciones,
  máquina de estados y contadores), sin compartir nada entre clientes.

Las imágenes se procesan en memoria y no se guardan.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend import schemas as s
from backend.config import Settings
from software import config as sw
from software import image_processing as ip
from software import inspection_manager as im
from software import inspection_result as ir
from software import presence_detector as pdet
from software.prediction_result import PredictionResult
from software.prediction_stabilizer import PredictionStabilizer

log = logging.getLogger("tapavision")

PREDICTION_STATUS = {sw.STATUS_APPROVED: s.APPROVED, sw.STATUS_REJECTED: s.REJECTED,
                     sw.STATUS_REVIEW: s.REVIEW_REQUIRED, sw.STATUS_INVALID_IMAGE: s.INVALID_IMAGE,
                     sw.STATUS_MODEL_UNAVAILABLE: s.MODEL_UNAVAILABLE, sw.STATUS_INFERENCE_ERROR: s.INFERENCE_ERROR}
MESSAGES = {
    s.APPROVED: "TAPARROSCA BUENA", s.REJECTED: "TAPARROSCA MALA", s.REVIEW_REQUIRED: "REQUIERE REVISIÓN",
    s.ANALYZING: "ANALIZANDO", s.CAP_DETECTED: "TAPARROSCA DETECTADA", s.WAITING_REMOVAL: "RETIRE LA TAPARROSCA",
    s.NO_CAP_DETECTED: "ESPERANDO TAPARROSCA", s.INCOMPLETE: "Se retiró antes de terminar: no se contabiliza.",
    s.NOT_CALIBRATED: "Calibre el fondo vacío antes de inspeccionar.",
    s.MODEL_UNAVAILABLE: "No hay un modelo entrenado disponible: la clasificación está bloqueada.",
    s.INFERENCE_ERROR: "Error durante la inferencia.", s.INVALID_IMAGE: "Imagen inválida.",
}
IMAGE_SIGNATURES = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")


class ImageRejected(ValueError):
    """La imagen recibida no es válida. ``status`` indica el código HTTP adecuado."""

    def __init__(self, message: str, http_status: int = 422):
        super().__init__(message)
        self.http_status = http_status


def decode_image(data: bytes, settings: Settings) -> np.ndarray:
    """Valida el formato REAL (firma de bytes, no la extensión) y decodifica a BGR en memoria."""
    if not data:
        raise ImageRejected("El archivo está vacío.")
    if len(data) > settings.max_upload_bytes:
        raise ImageRejected(f"La imagen supera el límite de {settings.max_upload_bytes // (1024 * 1024)} MB.", 413)
    is_webp = data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not (data.startswith(IMAGE_SIGNATURES) or is_webp):
        raise ImageRejected("Formato no compatible: envíe JPEG, PNG o WebP (las fotos HEIC no se aceptan).", 415)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # respeta la orientación EXIF
    if image is None:
        raise ImageRejected("No se pudo decodificar la imagen: el archivo está dañado o incompleto.")
    h, w = image.shape[:2]
    if min(h, w) < settings.min_image_side or max(h, w) > settings.max_image_side:
        raise ImageRejected(f"Dimensiones no admitidas ({w}×{h}). Lado menor ≥ {settings.min_image_side} px "
                            f"y lado mayor ≤ {settings.max_image_side} px.")
    return image


def compute_roi(frame_shape: tuple[int, ...], settings: Settings) -> ip.Rect:
    """La misma ROI que la Fase 8 (cuadrado centrado sobre el lado menor)."""
    return ip.compute_inspection_roi(frame_shape, settings.roi_size_ratio, settings.roi_offset_x,
                                     settings.roi_offset_y, None)


# ---------------------------------------------------------------------------
# Modelo (se carga una sola vez)
# ---------------------------------------------------------------------------

class ModelService:
    """Carga el modelo UNA vez y lo comparte. Si no existe, la clasificación queda bloqueada."""

    def __init__(self, settings: Settings, classifier_factory=None):
        self.settings = settings
        self._factory = classifier_factory
        self.classifier = None
        self.info = None
        self.error: str | None = None
        self._last_attempt = 0.0
        self._lock = threading.Lock()

    def _make(self):
        if self._factory is not None:
            return self._factory(self.settings.model_path)
        from software.predict import TaparroscaClassifier
        return TaparroscaClassifier(self.settings.model_path, check_quality=self.settings.check_quality,
                                    defect_threshold=self.settings.defect_threshold)

    def load(self) -> bool:
        """Intenta cargar el modelo. Nunca lanza: deja el motivo en ``error`` (sin rutas internas)."""
        from software.model_loader import (CorruptModelError, IncompatibleModelError, ModelLoadError,
                                           ModelNotFoundError, ModelNotTrainedError)
        with self._lock:
            self._last_attempt = time.monotonic()
            classifier = self._make()
            try:
                info = classifier.load()
                if not info.trained:
                    raise ModelNotTrainedError("no entrenado")
            except ModelNotFoundError:
                self.error = "No existe un modelo entrenado en models/. Entrénelo con python -m software.train."
            except ModelNotTrainedError:
                self.error = "El modelo existente no está entrenado: la clasificación está bloqueada."
            except CorruptModelError:
                self.error = "El archivo del modelo está dañado. Vuelva a promover un modelo válido."
            except IncompatibleModelError:
                self.error = "El modelo no es compatible con este proyecto (metadatos o mapeo de clases)."
            except ModelLoadError:
                self.error = "No se pudo cargar el modelo."
            except Exception:                      # noqa: BLE001 - TensorFlow puede lanzar errores variados
                log.exception("Error inesperado al cargar el modelo")
                self.error = "No se pudo cargar el modelo (error interno; vea la consola del servidor)."
            else:
                self.classifier, self.info, self.error = classifier, info, None
                log.info("Modelo %s cargado (entrada %s, umbral %.3f)", info.model_version, info.input_size,
                         info.threshold)
                return True
            log.warning("Modelo no disponible: %s", self.error)
            self.classifier = self.info = None
            return False

    @property
    def ready(self) -> bool:
        return self.classifier is not None

    @property
    def preprocessing(self):
        return getattr(self.info, "preprocessing", None)

    @property
    def threshold(self) -> float:
        return getattr(self.classifier, "decision_threshold", self.info.threshold)

    def roi(self, frame_shape: tuple[int, ...]) -> ip.Rect:
        if self.preprocessing is not None:
            return self.preprocessing.rect(frame_shape)
        return compute_roi(frame_shape, self.settings)

    def ensure_loaded(self) -> bool:
        """Reintenta cada ``model_retry_s`` si no hay modelo (p. ej. tras entrenar y promover uno)."""
        if self.ready:
            return True
        if time.monotonic() - self._last_attempt >= self.settings.model_retry_s:
            return self.load()
        return False

    def file_exists(self) -> bool:
        return self.settings.model_path.is_file()

    def metadata(self) -> dict:
        import json
        path = self.settings.model_path.parent / "metadata.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def predict(self, image: np.ndarray, roi: ip.Rect | None = None) -> PredictionResult:
        if roi is None and self.preprocessing is not None:
            # En modo continuo, la detección de presencia ya recortó el fotograma.
            height, width = image.shape[:2]
            roi = (0, 0, width, height)
        return self.classifier.predict_array(image, roi)

    def predict_cap(self, roi_image: np.ndarray, cap_box: ip.Rect | None) -> PredictionResult:
        """Clasifica la ROI usando la caja de la tapa del detector de presencia (fondo calibrado).

        Sin caja se comporta igual que ``predict``.
        """
        if cap_box is None:
            return self.predict(roi_image)
        height, width = roi_image.shape[:2]
        return self.classifier.predict_array(roi_image, (0, 0, width, height), cap_box=cap_box)


# ---------------------------------------------------------------------------
# Sesiones de inspección (una por celular)
# ---------------------------------------------------------------------------

@dataclass
class InspectionSession:
    session_id: str
    settings: Settings
    model: ModelService
    created: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    counters: s.Counters = field(default_factory=s.Counters)

    def __post_init__(self):
        p = self.settings.inspection
        self.lock = threading.Lock()
        self.detector = pdet.PresenceDetector(pdet.PresenceParams(calibration_frames=p.calibration_frames))
        self.frame_shape: tuple[int, int] | None = None      # resolución de la calibración
        self.roi: ip.Rect | None = None
        self._ids = 0
        self.manager = self._new_manager()

    # -- Máquina de estados ---------------------------------------------------

    def _next_id(self) -> str:
        self._ids += 1
        return f"{self.session_id[:8]}-{self._ids:04d}"

    def _new_manager(self) -> im.InspectionManager:
        p = self.settings.inspection
        ready = self.model.ready
        params = im.InspectionParams(frames_on=p.frames_on, frames_off=p.frames_off, min_on_ms=p.min_on_ms,
                                     stabilization_ms=p.stabilization_ms, min_absence_ms=p.min_absence_ms,
                                     inference_interval_ms=p.inference_interval_ms,
                                     max_inspection_ms=p.max_inspection_ms, max_invalid_frames=p.max_invalid_frames)
        manager = im.InspectionManager(
            self._classify if ready else None,               # sin modelo: solo presencia (no clasifica)
            self.model.threshold if ready else None,
            self.model.info.model_version if ready else None,
            session_id=self.session_id,
            stabilizer=PredictionStabilizer(window=p.window, strategy=p.strategy),
            params=params, id_factory=self._next_id)
        manager.reset_after_calibration()                    # exige ver la ROI vacía antes de inspeccionar
        return manager

    def _refresh_manager(self) -> None:
        """Usa el modelo en cuanto esté disponible (sin mezclar inspecciones en curso)."""
        has_model = self.manager.classify is not None
        if self.manager.is_active:
            return
        if has_model != self.model.ready or self.manager.state == im.ERROR:
            self.manager = self._new_manager()

    # -- Calibración ------------------------------------------------------------

    def calibrate(self, frames: list[np.ndarray]) -> dict:
        shapes = {f.shape[:2] for f in frames}
        if len(shapes) != 1:
            raise pdet.CalibrationError("Los fotogramas de calibración tienen tamaños distintos (¿giró el celular?).")
        if self.manager.is_active:
            raise pdet.CalibrationError("Hay una inspección en curso: retire la taparrosca antes de calibrar.")
        shape = frames[0].shape
        roi = self.model.roi(shape)
        info = self.detector.calibrate([ip.crop_roi(f, roi) for f in frames], roi, shape)
        self.frame_shape, self.roi = shape[:2], roi
        self.manager = self._new_manager()
        return info

    # -- Fotograma ----------------------------------------------------------------

    def process(self, frame: np.ndarray, now_ms: float) -> dict:
        """Procesa un fotograma recibido. Devuelve los campos de ``PredictionResponse``."""
        self.last_seen = time.monotonic()
        h, w = frame.shape[:2]
        out: dict = {"frame_size": [w, h], "counters": self.counters}
        if self.frame_shape is not None and frame.shape[:2] != self.frame_shape:
            self.detector.reset()                    # cambió la orientación o la resolución
            self.frame_shape = self.roi = None
            self.manager = self._new_manager()
            return out | {"status": s.NOT_CALIBRATED,
                          "message": "Cambió la orientación o la resolución de la cámara: vuelva a calibrar."}
        if not self.detector.is_calibrated:
            return out | {"status": s.NOT_CALIBRATED, "message": MESSAGES[s.NOT_CALIBRATED],
                          "roi": list(self.model.roi(frame.shape))}
        self._refresh_manager()
        if self.roi != self.model.roi(frame.shape):
            self.detector.reset()
            self.frame_shape = self.roi = None
            self.manager = self._new_manager()
            return out | {"status": s.NOT_CALIBRATED,
                          "message": "Cambió la región del modelo: vuelva a calibrar el fondo.",
                          "roi": list(self.model.roi(frame.shape))}
        out["roi"] = list(self.roi)
        roi_image = ip.crop_roi(frame, self.roi)
        presence = self.detector.detect(roi_image)
        self._presence = presence
        out["presence"] = presence.state
        result = self.manager.update(presence, roi_image, now_ms)
        if result is not None:
            return out | self._from_result(result)
        return out | self._from_state(presence)

    def _classify(self, roi_image: np.ndarray) -> PredictionResult:
        """Clasifica con la caja de la tapa del último fotograma analizado (si la hay)."""
        presence = getattr(self, "_presence", None)
        box = None
        if presence is not None and presence.bbox is not None and presence.state == pdet.PRESENT:
            side = roi_image.shape[0]
            box = tuple(int(round(v * side)) for v in presence.bbox)
            if box[2] <= 0 or box[3] <= 0:
                box = None
        return self.model.predict_cap(roi_image, box)

    def _from_result(self, r: ir.InspectionResult) -> dict:
        """Inspección terminada: se cuenta UNA vez (el gestor emite cada resultado una sola vez)."""
        status = {ir.APPROVED: s.APPROVED, ir.REJECTED: s.REJECTED, ir.REVIEW_REQUIRED: s.REVIEW_REQUIRED,
                  ir.INCOMPLETE: s.INCOMPLETE}.get(r.status, s.INFERENCE_ERROR)
        if status == s.INFERENCE_ERROR and r.error_message and "Modelo no disponible" in r.error_message:
            status = s.MODEL_UNAVAILABLE
        key = {s.APPROVED: "approved", s.REJECTED: "rejected", s.REVIEW_REQUIRED: "review",
               s.INCOMPLETE: "incomplete"}.get(status, "errors")
        setattr(self.counters, key, getattr(self.counters, key) + 1)
        return self._result_fields(r, status) | {"message": MESSAGES[status]}

    def _result_fields(self, r: ir.InspectionResult, status: str) -> dict:
        decided = status in (s.APPROVED, s.REJECTED, s.WAITING_REMOVAL) and r.predicted_class is not None
        return {"status": status, "inspection_id": r.inspection_id,
                "label": r.class_name if decided else None, "class_id": r.predicted_class if decided else None,
                "approved": bool(decided and r.approved), "score": r.aggregated_score, "threshold": r.threshold,
                "prediction_count": r.prediction_count, "inference_time_ms": r.inference_time_ms,
                "warnings": list(r.warnings)}

    def _from_state(self, presence: pdet.PresenceResult) -> dict:
        m = self.manager
        state = m.state
        threshold = m.threshold
        if state in (im.CAP_DETECTED, im.STABILIZING, im.CLASSIFYING):
            if m.classify is None:                       # solo presencia: no se finge un análisis
                return {"status": s.MODEL_UNAVAILABLE,
                        "message": "Taparrosca detectada, pero no hay modelo entrenado: no se clasifica."}
            return {"status": s.ANALYZING, "message": MESSAGES[s.ANALYZING], "inspection_id": m.current_id,
                    "prediction_count": len(m.stabilizer.scores), "threshold": threshold}
        if state == im.WAITING_FOR_REMOVAL:
            if m.classify is None:
                if presence.state == pdet.EMPTY:
                    return {"status": s.NO_CAP_DETECTED, "message": MESSAGES[s.NO_CAP_DETECTED]}
                return {"status": s.MODEL_UNAVAILABLE,
                        "message": "Taparroscas detectadas, pero no hay modelo entrenado: no se clasifican."}
            last = m.last_result
            if last is not None and last.status in (ir.APPROVED, ir.REJECTED, ir.REVIEW_REQUIRED) \
                    and presence.state != pdet.EMPTY:
                shown = {ir.APPROVED: s.APPROVED, ir.REJECTED: s.REJECTED}.get(last.status, s.REVIEW_REQUIRED)
                return self._result_fields(last, s.WAITING_REMOVAL) | {
                    "message": f"{MESSAGES[s.WAITING_REMOVAL]} · {MESSAGES[shown]}"}
            return {"status": s.NO_CAP_DETECTED, "message": MESSAGES[s.NO_CAP_DETECTED]}
        if state == im.ERROR:
            return {"status": s.MODEL_UNAVAILABLE, "message": m.error_message or MESSAGES[s.MODEL_UNAVAILABLE]}
        # WAITING_FOR_CAP
        if presence.state == pdet.PRESENT:
            return {"status": s.CAP_DETECTED, "message": MESSAGES[s.CAP_DETECTED], "threshold": threshold}
        if presence.state in (pdet.AMBIGUOUS, pdet.MULTIPLE):
            return {"status": s.NO_CAP_DETECTED, "message": MESSAGES[s.NO_CAP_DETECTED],
                    "warnings": [presence.reason or "Escena ambigua: revise la iluminación o recalibre."]}
        return {"status": s.NO_CAP_DETECTED, "message": MESSAGES[s.NO_CAP_DETECTED], "threshold": threshold}


class SessionStore:
    """Sesiones independientes por cliente, con caducidad por inactividad."""

    def __init__(self, settings: Settings, model: ModelService):
        self.settings = settings
        self.model = model
        self._sessions: dict[str, InspectionSession] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def create(self) -> InspectionSession:
        self.cleanup()
        with self._lock:
            if len(self._sessions) >= self.settings.max_sessions:
                oldest = min(self._sessions.values(), key=lambda x: x.last_seen)
                del self._sessions[oldest.session_id]
            session = InspectionSession(uuid.uuid4().hex, self.settings, self.model)
            self._sessions[session.session_id] = session
            return session

    def get(self, session_id: str) -> InspectionSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None
        now = time.monotonic()
        if now - session.last_seen > self.settings.session_ttl_s:
            self.remove(session_id)
            return None
        session.last_seen = now                       # cualquier solicitud cuenta como actividad
        return session

    def remove(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def cleanup(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, v in self._sessions.items() if now - v.last_seen > self.settings.session_ttl_s]
            for key in expired:
                del self._sessions[key]
        return len(expired)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
