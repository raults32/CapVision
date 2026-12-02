"""Resultado estructurado de una inspección individual (Fase 7).

Un ``PredictionResult`` describe SIEMPRE lo que ocurrió con una imagen, incluso
cuando no hubo predicción (imagen inválida, modelo no disponible, error). Los
campos que no pudieron obtenerse quedan en ``None``: nunca se rellenan con
valores ficticios.

Distinciones importantes:
- ``score_good``: salida sigmoide de la red (no es una probabilidad calibrada).
- ``predicted_class``: 1 si ``score_good >= threshold``, si no 0.
- ``approved``: decisión operativa. Solo es ``True`` con estado ``APROBADA``;
  en revisión, imagen inválida o error, la tapa NO se aprueba.
- ``status``: estado de inspección (ver ``config.PREDICTION_STATUSES`` y
  ``config.OPERATIONAL_ERROR_STATUSES``). Un problema operativo no es un
  defecto confirmado de la taparrosca.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from software import config

# Nombres legibles de las clases para mostrar resultados.
CLASS_NAMES: dict[int, str] = {1: "buena", 0: "mala"}


def new_prediction_id() -> str:
    """Identificador único (UUID4 en hexadecimal) para evitar registros duplicados."""
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


@dataclass
class PredictionResult:
    """Resultado de clasificar una imagen. Ver el docstring del módulo."""

    status: str
    prediction_id: str = field(default_factory=new_prediction_id)
    timestamp: str = field(default_factory=now_iso)
    image_path: str | None = None
    image_name: str | None = None
    model_path: str | None = None
    model_version: str | None = None
    predicted_class: int | None = None
    class_name: str | None = None
    score_good: float | None = None
    score_bad: float | None = None
    threshold: float | None = None
    approved: bool = False
    calibrated_confidence: float | None = None   # solo si se comprobó la calibración (hoy: nunca)
    inference_time_ms: float | None = None
    preprocessing_time_ms: float | None = None
    total_processing_time_ms: float | None = None
    image_width: int | None = None
    image_height: int | None = None
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None

    def __post_init__(self) -> None:
        allowed = config.PREDICTION_STATUSES + config.OPERATIONAL_ERROR_STATUSES
        if self.status not in allowed:
            raise ValueError(f"Estado de inspección desconocido '{self.status}'. Válidos: {allowed}.")
        if self.approved and self.status != config.STATUS_APPROVED:
            raise ValueError("Solo un resultado con estado APROBADA puede tener approved=True.")
        if self.image_path and not self.image_name:
            self.image_name = Path(self.image_path).name

    # -- Consultas ----------------------------------------------------------

    @property
    def is_prediction(self) -> bool:
        """``True`` si el modelo produjo una predicción válida (aprobada, no aprobada o en revisión)."""
        return self.status in config.PREDICTION_STATUSES

    @property
    def is_operational_error(self) -> bool:
        """``True`` para imagen inválida, modelo no disponible o error de inferencia."""
        return self.status in config.OPERATIONAL_ERROR_STATUSES

    # -- Serialización ------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict) -> "PredictionResult":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def prediction_result(score: float, threshold: float, review_margin: float | None = None,
                      **extra) -> PredictionResult:
    """Construye el resultado de una predicción VÁLIDA a partir del score.

    Regla de decisión (mapeo de ``config.CLASS_MAPPING``): ``score >= umbral``
    -> clase 1 (buena); si no, clase 0 (mala). Con ``review_margin``, un score
    a menos de ese margen del umbral queda en ``REQUIERE_REVISION`` y no se
    aprueba automáticamente (la clase predicha se conserva como referencia).
    """
    score = float(score)
    predicted = 1 if score >= threshold else 0
    if review_margin and abs(score - threshold) < review_margin:
        status = config.STATUS_REVIEW
    else:
        status = config.STATUS_APPROVED if predicted == 1 else config.STATUS_REJECTED
    return PredictionResult(
        status=status,
        predicted_class=predicted,
        class_name=CLASS_NAMES[predicted],
        score_good=score,
        score_bad=1.0 - score,
        threshold=float(threshold),
        approved=status == config.STATUS_APPROVED,
        **extra,
    )


def error_result(status: str, message: str, **extra) -> PredictionResult:
    """Resultado SIN predicción: la decisión operativa es no aprobar y se registra el motivo."""
    if status not in config.OPERATIONAL_ERROR_STATUSES:
        raise ValueError(f"'{status}' no es un estado de error operativo.")
    return PredictionResult(status=status, error_message=message, approved=False, **extra)
