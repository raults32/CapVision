"""Máquina de estados del ciclo de inspección (Fase 8).

No accede a la cámara ni carga el modelo: recibe, por cada fotograma, el
resultado del detector de presencia, la ROI y el instante (ms), y una función
``classify(roi) -> PredictionResult`` (el motor de la Fase 7). Así puede
probarse con secuencias simuladas y reutilizarse desde una interfaz gráfica.

    WAITING_FOR_CAP ─(presente N fotogramas y ≥ t_on)─► CAP_DETECTED
    CAP_DETECTED ──────────────────────────────────────► STABILIZING
    STABILIZING ─(quieta ≥ STABILIZATION_MS)───────────► CLASSIFYING
    CLASSIFYING ─(ventana llena)─► APPROVED / REJECTED / REVIEW_REQUIRED
    (resultado) ───────────────────────────────────────► WAITING_FOR_REMOVAL
    WAITING_FOR_REMOVAL ─(vacía N fotogramas y ≥ MIN_ABSENCE_MS)─► WAITING_FOR_CAP

    Retirada antes de decidir  -> INCOMPLETE (no se aprueba)
    Tiempo excedido / inestable / inválidas -> REVIEW_REQUIRED
    Error de inferencia        -> ERROR (inspección), modelo no disponible -> ERROR (sistema detenido)

Prevención de duplicados: una inspección por ciclo de presencia. Tras el
resultado, la tapa puede seguir en la ROI el tiempo que sea: no se vuelve a
inspeccionar hasta que la ROI quede VACÍA (transición presencia -> ausencia),
no por un temporizador.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Callable

import numpy as np

from software import config
from software import inspection_result as ir
from software import presence_detector as pd
from software.prediction_result import CLASS_NAMES, PredictionResult
from software.prediction_stabilizer import (DECISION_APPROVED, DECISION_REJECTED, PredictionStabilizer,
                                            StabilizedDecision)

WAITING_FOR_CAP = "WAITING_FOR_CAP"
CAP_DETECTED = "CAP_DETECTED"
STABILIZING = "STABILIZING"
CLASSIFYING = "CLASSIFYING"
APPROVED = "APPROVED"
REJECTED = "REJECTED"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
WAITING_FOR_REMOVAL = "WAITING_FOR_REMOVAL"
ERROR = "ERROR"
PAUSED = "PAUSED"
ACTIVE_STATES = (CAP_DETECTED, STABILIZING, CLASSIFYING)
RESULT_STATES = (APPROVED, REJECTED, REVIEW_REQUIRED)


@dataclass
class InspectionParams:
    """Parámetros temporales (PROVISIONALES). Se combinan fotogramas Y milisegundos reales."""

    frames_on: int = config.PRESENCE_FRAMES_ON
    frames_off: int = config.PRESENCE_FRAMES_OFF
    min_on_ms: float = config.PRESENCE_MIN_ON_MS
    stabilization_ms: float = config.STABILIZATION_MS
    max_shift: float = config.STABILITY_MAX_SHIFT
    min_absence_ms: float = config.MIN_ABSENCE_MS
    inference_interval_ms: float = config.INFERENCE_INTERVAL_MS
    max_inspection_ms: float = config.MAX_INSPECTION_MS
    max_invalid_frames: int = config.MAX_INVALID_FRAMES


class InspectionManager:
    """Controla el ciclo de inspección. Ver el docstring del módulo.

    Args:
        classify: función que clasifica la ROI (``TaparroscaClassifier.predict_array``).
            ``None`` = modo SOLO PRESENCIA: cuenta ciclos de presencia estables
            (para validar detección y conteo sin modelo) y no genera inspecciones.
        threshold: umbral del modelo (de sus metadatos, Fase 6).
        model_version: versión del modelo para el registro.
        session_id: sesión a la que pertenecen las inspecciones.
        id_factory: genera identificadores únicos (por defecto ``INS-000001``…).
    """

    def __init__(self, classify: Callable[[np.ndarray], PredictionResult] | None, threshold: float | None,
                 model_version: str | None = None, session_id: str | None = None,
                 stabilizer: PredictionStabilizer | None = None, params: InspectionParams | None = None,
                 id_factory: Callable[[], str] | None = None):
        self.classify = classify
        self.threshold = None if threshold is None else float(threshold)
        self.presence_cycles = 0               # tapas detectadas de forma estable (una por ciclo)
        self.model_version = model_version
        self.session_id = session_id
        self.stabilizer = stabilizer or PredictionStabilizer()
        self.params = params or InspectionParams()
        self._counter = 0
        self._id_factory = id_factory or self._default_id
        self._now = 0.0
        self.state = WAITING_FOR_CAP
        self.error_message: str | None = None
        self.last_result: ir.InspectionResult | None = None
        self._finished_ids: set[str] = set()
        self._on_frames = self._off_frames = 0
        self._on_since: float | None = None
        self._off_since: float | None = None
        self._clear_inspection()

    # -- Utilidades -------------------------------------------------------------

    def _default_id(self) -> str:
        self._counter += 1
        return f"INS-{self._counter:06d}"

    def _clear_inspection(self) -> None:
        self.current_id: str | None = None
        self._start_ms: float | None = None
        self._stable_since: float | None = None
        self._last_centroid: tuple[float, float] | None = None
        self._last_inference_ms: float | None = None
        self._inference_times: list[float] = []
        self._last_score: float | None = None
        self._invalid_frames = 0
        self._warnings: list[str] = []

    @property
    def is_active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def elapsed_ms(self) -> float | None:
        return None if self._start_ms is None else self._now - self._start_ms

    def _track_presence(self, presence: pd.PresenceResult, now: float) -> None:
        if presence.state == pd.PRESENT:
            self._on_frames += 1
            self._on_since = now if self._on_frames == 1 else self._on_since
            self._off_frames, self._off_since = 0, None
        elif presence.state == pd.EMPTY:
            self._off_frames += 1
            self._off_since = now if self._off_frames == 1 else self._off_since
            self._on_frames, self._on_since = 0, None
        else:   # posible, ambigua, múltiple o sin calibrar: ni presencia firme ni ausencia firme
            self._on_frames, self._on_since = 0, None
            self._off_frames, self._off_since = 0, None

    def _absent_long_enough(self, now: float) -> bool:
        return (self._off_frames >= self.params.frames_off and self._off_since is not None
                and now - self._off_since >= self.params.min_absence_ms)

    # -- Cierre de una inspección ---------------------------------------------------

    def _finish(self, status: str, now: float, decision: StabilizedDecision | None = None,
                message: str | None = None) -> ir.InspectionResult | None:
        """Crea el resultado UNA sola vez por inspección (registro idempotente)."""
        if self.current_id is None or self.current_id in self._finished_ids:
            self._clear_inspection()           # modo solo presencia: no hay inspección que registrar
            self.state = WAITING_FOR_REMOVAL
            return None
        warnings = list(self._warnings)
        aggregated = decision.aggregated_score if decision else None
        predicted = None
        if status in (ir.APPROVED, ir.REJECTED):
            predicted = 1 if status == ir.APPROVED else 0
        if decision and status == ir.REVIEW_REQUIRED and decision.reason:
            warnings.append(decision.reason)
        result = ir.InspectionResult(
            inspection_id=self.current_id,
            session_id=self.session_id,
            status=status,
            model_version=self.model_version,
            predicted_class=predicted,
            class_name=CLASS_NAMES[predicted] if predicted is not None else None,
            approved=status == ir.APPROVED,
            score_good=self._last_score,
            score_bad=None if aggregated is None else 1.0 - aggregated,
            aggregated_score=aggregated,
            threshold=self.threshold,
            prediction_count=len(self.stabilizer.scores),
            aggregation=self.stabilizer.strategy,
            score_spread=decision.spread if decision else None,
            scores=list(self.stabilizer.scores),
            inference_time_ms=statistics.fmean(self._inference_times) if self._inference_times else None,
            inspection_time_ms=None if self._start_ms is None else now - self._start_ms,
            presence_detected=True,
            warnings=warnings,
            error_message=message,
        )
        self._finished_ids.add(self.current_id)
        self.last_result = result
        self.stabilizer.reset(None)
        self._clear_inspection()
        self.state = status if status in RESULT_STATES else WAITING_FOR_REMOVAL
        return result

    # -- Ciclo principal ------------------------------------------------------------

    def update(self, presence: pd.PresenceResult, roi_image: np.ndarray | None, now: float) -> ir.InspectionResult | None:
        """Procesa un fotograma. Devuelve un ``InspectionResult`` cuando una inspección termina."""
        self._now = now
        if self.state in (PAUSED, ERROR):
            return None
        self._track_presence(presence, now)
        if self.state in RESULT_STATES:
            self.state = WAITING_FOR_REMOVAL

        if self.state == WAITING_FOR_REMOVAL:
            if self._absent_long_enough(now):
                self.state = WAITING_FOR_CAP
            return None

        if self.state == WAITING_FOR_CAP:
            if (self._on_frames >= self.params.frames_on and self._on_since is not None
                    and now - self._on_since >= self.params.min_on_ms):
                self._clear_inspection()
                self.presence_cycles += 1
                self.current_id = self._id_factory() if self.classify is not None else None
                self._start_ms = self._on_since
                self.stabilizer.reset(self.current_id)
                self._last_centroid = presence.centroid
                self._stable_since = now
                self.state = CAP_DETECTED
            return None

        # --- Inspección activa ---
        if self._off_frames >= self.params.frames_off:
            return self._finish(ir.INCOMPLETE, now, message="La taparrosca se retiró antes de terminar la inspección.")
        if now - self._start_ms > self.params.max_inspection_ms:
            decision = self.stabilizer.decide(self.threshold, force=True)
            return self._finish(ir.REVIEW_REQUIRED, now, decision,
                                f"Tiempo de inspección excedido ({self.params.max_inspection_ms:.0f} ms).")
        if presence.state != pd.PRESENT:
            if presence.state == pd.MULTIPLE and "Múltiples objetos en la ROI." not in self._warnings:
                self._warnings.append("Múltiples objetos en la ROI.")
            self._stable_since = None          # no se clasifica sin presencia firme
            return None

        moved = (self._last_centroid is not None and presence.centroid is not None
                 and max(abs(a - b) for a, b in zip(presence.centroid, self._last_centroid)) > self.params.max_shift)
        self._last_centroid = presence.centroid
        if moved:
            self._stable_since = now
            if self.state == CLASSIFYING:      # se movió: se descartan los scores y se vuelve a estabilizar
                self.stabilizer.reset(self.current_id)
                self.state = STABILIZING
            return None
        if self._stable_since is None:
            self._stable_since = now

        if self.state in (CAP_DETECTED, STABILIZING):
            self.state = STABILIZING
            if now - self._stable_since < self.params.stabilization_ms:
                return None
            if self.classify is None:          # modo solo presencia: se cuenta el ciclo, no se clasifica
                self._clear_inspection()
                self.state = WAITING_FOR_REMOVAL
                return None
            self.state = CLASSIFYING

        # CLASSIFYING
        if self._last_inference_ms is not None and now - self._last_inference_ms < self.params.inference_interval_ms:
            return None
        self._last_inference_ms = now
        prediction = self.classify(roi_image)
        if prediction.inference_time_ms is not None:
            self._inference_times.append(prediction.inference_time_ms)
        if prediction.is_prediction:
            self._invalid_frames = 0
            self._last_score = prediction.score_good
            self.stabilizer.add(prediction.score_good, self.current_id)
            for w in prediction.warnings:
                if w not in self._warnings:
                    self._warnings.append(w)
        elif prediction.status == config.STATUS_INVALID_IMAGE:
            self._invalid_frames += 1
            if self._invalid_frames >= self.params.max_invalid_frames:
                return self._finish(ir.REVIEW_REQUIRED, now, message=f"Fotogramas inválidos: {prediction.error_message}")
            return None
        elif prediction.status == config.STATUS_MODEL_UNAVAILABLE:
            return self.halt(f"Modelo no disponible: {prediction.error_message}", now)
        else:
            return self._finish(ir.ERROR, now, message=f"Error de inferencia: {prediction.error_message}")

        decision = self.stabilizer.decide(self.threshold)
        if decision is None:
            return None
        status = {DECISION_APPROVED: ir.APPROVED, DECISION_REJECTED: ir.REJECTED}.get(decision.decision,
                                                                                    ir.REVIEW_REQUIRED)
        return self._finish(status, now, decision)

    # -- Control externo ------------------------------------------------------------

    def pause(self, now: float) -> ir.InspectionResult | None:
        """Pausa; una inspección en curso se cierra como INCOMPLETE (nunca se mezcla con otra)."""
        self._now = now
        result = self._finish(ir.INCOMPLETE, now, message="Inspección cancelada por pausa.") if self.is_active else None
        if self.state != ERROR:
            self.state = PAUSED
        return result

    def resume(self) -> None:
        """Reanuda exigiendo primero la ROI vacía: la tapa que estaba no se cuenta dos veces."""
        if self.state == PAUSED:
            self.state = WAITING_FOR_REMOVAL
            self._on_frames = self._off_frames = 0
            self._on_since = self._off_since = None

    def halt(self, reason: str, now: float | None = None) -> ir.InspectionResult | None:
        """Error crítico: detiene las inspecciones automáticas de forma controlada."""
        result = None
        if self.is_active:
            result = self._finish(ir.ERROR, now if now is not None else self._now, message=reason)
        self.state = ERROR
        self.error_message = reason
        return result

    def reset_after_calibration(self) -> None:
        """Tras recalibrar el fondo se exige ver la ROI vacía antes de inspeccionar."""
        if self.is_active:
            raise RuntimeError("No se puede recalibrar durante una inspección.")
        if self.state != ERROR:
            self.state = WAITING_FOR_REMOVAL
        self._on_frames = self._off_frames = 0
        self._on_since = self._off_since = None
