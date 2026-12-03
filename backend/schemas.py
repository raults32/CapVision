"""Esquemas JSON de la API (Pydantic).

Mapeo de clases de las fases anteriores: buena = 1 = TRUE, mala = 0 = FALSE.
Cuando no hay una predicción válida, ``label`` y ``class_id`` son ``null`` y
``approved`` es ``false``: un error, la ausencia de taparrosca o la falta de
modelo NUNCA se presentan como una taparrosca mala.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Estados que devuelve /api/predict
APPROVED = "APPROVED"                  # TAPARROSCA BUENA (TRUE)
REJECTED = "REJECTED"                  # TAPARROSCA MALA (FALSE)
REVIEW_REQUIRED = "REVIEW_REQUIRED"    # no se pudo estabilizar o score dudoso
ANALYZING = "ANALYZING"                # taparrosca presente, reuniendo predicciones
CAP_DETECTED = "CAP_DETECTED"          # presencia vista, todavía no confirmada
WAITING_REMOVAL = "WAITING_REMOVAL"    # resultado emitido; retire la taparrosca
NO_CAP_DETECTED = "NO_CAP_DETECTED"    # ROI vacía (o escena ambigua): no se clasifica
INCOMPLETE = "INCOMPLETE"              # se retiró antes de terminar: no se cuenta
NOT_CALIBRATED = "NOT_CALIBRATED"      # falta calibrar el fondo vacío
INVALID_IMAGE = "INVALID_IMAGE"
MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
INFERENCE_ERROR = "INFERENCE_ERROR"

Status = Literal["APPROVED", "REJECTED", "REVIEW_REQUIRED", "ANALYZING", "CAP_DETECTED", "WAITING_REMOVAL",
                 "NO_CAP_DETECTED", "INCOMPLETE", "NOT_CALIBRATED", "INVALID_IMAGE", "MODEL_UNAVAILABLE",
                 "INFERENCE_ERROR"]


class Counters(BaseModel):
    approved: int = 0
    rejected: int = 0
    review: int = 0
    incomplete: int = 0
    errors: int = 0


class PredictionResponse(BaseModel):
    success: bool = Field(description="true si la petición se procesó (aunque no haya taparrosca)")
    prediction_id: str
    session_id: str | None = None
    seq: int | None = Field(None, description="Número de envío del cliente (para descartar respuestas antiguas)")
    mode: Literal["session", "single"]
    status: Status
    message: str
    label: Literal["buena", "mala"] | None = None
    class_id: Literal[0, 1] | None = None
    clase: Literal["Buena", "Mala"] | None = None
    probabilidad_defecto: float | None = None
    umbral_usado: float | None = None
    approved: bool = False
    score: float | None = Field(None, description="Probabilidad de BUENA (salida sigmoide); agregada si hay ventana")
    threshold: float | None = None
    inspection_id: str | None = None
    prediction_count: int = 0
    window: int | None = None
    inference_time_ms: float | None = None
    processing_time_ms: float
    presence: str | None = None
    roi: list[int] | None = Field(None, description="[x, y, ancho, alto] en píxeles de la imagen recibida")
    frame_size: list[int] | None = Field(None, description="[ancho, alto] de la imagen recibida")
    counters: Counters | None = None
    model_version: str | None = None
    warnings: list[str] = []


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    status: str
    message: str
    seq: int | None = None


class SessionResponse(BaseModel):
    session_id: str
    calibrated: bool
    ttl_s: float
    calibration_frames: int
    model_ready: bool


class CalibrationResponse(BaseModel):
    success: bool
    session_id: str
    calibrated: bool
    message: str
    frames: int
    noise: float | None = None
    roi: list[int] | None = None
    frame_size: list[int] | None = None


class HealthResponse(BaseModel):
    server: Literal["ok"] = "ok"
    model_available: bool = Field(description="Existe el archivo del modelo")
    model_trained: bool
    ready: bool = Field(description="Modelo cargado y listo para inferencia")
    model_version: str | None = None
    message: str
    active_sessions: int
    https: bool


class ModelInfoResponse(BaseModel):
    ready: bool
    model_name: str | None = None
    model_version: str | None = None
    input_size: list[int] | None = Field(None, description="[alto, ancho, canales]")
    class_mapping: dict[str, int]
    positive_class: str = "buenas"
    threshold: float | None = None
    threshold_status: str | None = None
    threshold_validated: bool = False
    model_status: str | None = None
    roi: dict
    inspection: dict
    message: str
