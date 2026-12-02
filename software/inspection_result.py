"""Resultado de la inspección de UNA taparrosca en tiempo real (Fase 8).

Una inspección agrupa varios fotogramas de la misma tapa (``PredictionResult``
de la Fase 7) en una sola decisión. Estados:

    APPROVED         decisión válida: tapa buena -> approved = True (TRUE / 1)
    REJECTED         decisión válida: el modelo la clasificó como defectuosa (FALSE / 0)
    REVIEW_REQUIRED  hubo una tapa, pero los datos no permiten decidir con seguridad
    INCOMPLETE       la tapa se retiró (o se pausó) antes de terminar
    ERROR            problema operativo (inferencia, modelo, cámara)

La AUSENCIA de taparrosca no genera inspección. Solo APPROVED y REJECTED son
decisiones válidas; revisión, incompleta y error nunca se aprueban y NUNCA se
cuentan como defectos confirmados. Lo que no se pudo obtener queda en ``None``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

APPROVED = "APPROVED"
REJECTED = "REJECTED"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
INCOMPLETE = "INCOMPLETE"
ERROR = "ERROR"
INSPECTION_STATUSES = (APPROVED, REJECTED, REVIEW_REQUIRED, INCOMPLETE, ERROR)
DECISION_STATUSES = (APPROVED, REJECTED)

DESCRIPTIONS = {
    APPROVED: "Taparrosca aprobada",
    REJECTED: "Taparrosca clasificada como defectuosa",
    REVIEW_REQUIRED: "Taparrosca pendiente de revisión",
    INCOMPLETE: "Inspección incompleta",
    ERROR: "Error operativo",
}

CSV_FIELDS = (
    "inspection_id", "session_id", "timestamp", "model_version", "predicted_class", "class_name", "approved",
    "status", "description", "score_good", "score_bad", "aggregated_score", "threshold", "prediction_count",
    "aggregation", "score_spread", "inference_time_ms", "inspection_time_ms", "presence_detected", "warnings",
    "error_message", "evidence",
)


@dataclass
class InspectionResult:
    inspection_id: str
    session_id: str | None
    status: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))
    model_version: str | None = None
    predicted_class: int | None = None
    class_name: str | None = None
    approved: bool = False
    score_good: float | None = None          # último score válido de la red
    score_bad: float | None = None           # 1 - aggregated_score
    aggregated_score: float | None = None    # score agregado (mediana por defecto) comparado con el umbral
    threshold: float | None = None
    prediction_count: int = 0
    aggregation: str | None = None
    score_spread: float | None = None
    scores: list[float] = field(default_factory=list)
    inference_time_ms: float | None = None   # media de las inferencias de esta inspección
    inspection_time_ms: float | None = None  # desde la detección de la tapa hasta la decisión
    presence_detected: bool = True
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None
    evidence: str | None = None

    def __post_init__(self) -> None:
        if self.status not in INSPECTION_STATUSES:
            raise ValueError(f"Estado de inspección desconocido '{self.status}'.")
        if self.approved and self.status != APPROVED:
            raise ValueError("Solo una inspección APPROVED puede tener approved=True.")

    @property
    def is_decision(self) -> bool:
        """``True`` solo para APPROVED y REJECTED."""
        return self.status in DECISION_STATUSES

    @property
    def description(self) -> str:
        return DESCRIPTIONS[self.status]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["description"] = self.description
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def csv_row(self) -> dict:
        data = self.to_dict()
        data["warnings"] = " | ".join(self.warnings)
        return {k: ("" if data.get(k) is None else data.get(k)) for k in CSV_FIELDS}
