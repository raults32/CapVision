"""Estabilización de las predicciones de varios fotogramas de UNA taparrosca (Fase 8).

Un score aislado puede variar por movimiento, reflejos o desenfoque. Antes de
decidir se reúnen ``window`` predicciones válidas de la misma inspección y se
agregan:

- ``median`` (referencia): mediana de los scores; un valor extremo aislado no la mueve.
- ``mean``: promedio.
- ``vote``: mayoría de las decisiones por fotograma (score >= umbral).
- ``consecutive``: las últimas ``window`` decisiones deben coincidir.

Además se exige consistencia: si la dispersión (máx − mín) supera
``max_spread`` o menos de ``min_agreement`` de los fotogramas coincide con la
decisión agregada, el resultado es REVIEW_REQUIRED y no se aprueba.

IMPORTANTE: el umbral se validó con imágenes individuales (Fase 6). Que la
mediana de 5 fotogramas conserve ese desempeño NO está demostrado: debe
comprobarse con secuencias de taparroscas reales (docs/protocolo_inspeccion.md).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from software import config

STRATEGIES = ("median", "mean", "vote", "consecutive")

DECISION_APPROVED = "APPROVED"
DECISION_REJECTED = "REJECTED"
DECISION_REVIEW = "REVIEW_REQUIRED"


class StabilizerError(ValueError):
    """Uso incorrecto del estabilizador (p. ej. mezclar inspecciones)."""


@dataclass
class StabilizedDecision:
    decision: str                     # APPROVED / REJECTED / REVIEW_REQUIRED
    aggregated_score: float | None
    prediction_count: int
    spread: float | None
    agreement: float | None           # fracción de fotogramas que coinciden con la decisión agregada
    strategy: str
    scores: list[float] = field(default_factory=list)
    reason: str = ""


class PredictionStabilizer:
    """Acumula scores de UNA inspección y decide cuando hay suficientes."""

    def __init__(self, window: int = config.PREDICTION_WINDOW, strategy: str = config.PREDICTION_STRATEGY,
                 max_spread: float = config.PREDICTION_MAX_SPREAD,
                 min_agreement: float = config.PREDICTION_MIN_AGREEMENT):
        if window < 1:
            raise ValueError("La ventana debe tener al menos una predicción.")
        if strategy not in STRATEGIES:
            raise ValueError(f"Estrategia desconocida '{strategy}'. Opciones: {STRATEGIES}.")
        self.window = window
        self.strategy = strategy
        self.max_spread = max_spread
        self.min_agreement = min_agreement
        self.inspection_id: str | None = None
        self.scores: list[float] = []

    def reset(self, inspection_id: str | None = None) -> None:
        """Vacía la ventana por completo (al iniciar cada inspección)."""
        self.inspection_id = inspection_id
        self.scores = []

    def add(self, score: float, inspection_id: str) -> None:
        """Agrega un score válido. Rechaza scores de otra inspección (predicciones tardías)."""
        if inspection_id != self.inspection_id:
            raise StabilizerError(
                f"Score de la inspección {inspection_id} rechazado: la ventana pertenece a {self.inspection_id}."
            )
        if not 0.0 <= float(score) <= 1.0:
            raise StabilizerError(f"Score inválido {score}.")
        self.scores.append(float(score))

    @property
    def is_full(self) -> bool:
        return len(self.scores) >= self.window

    # DECISIÓN FINAL: junta las predicciones de la misma tapa (en la app web, la MEDIANA
    # de 3; ver backend/config.py) y la compara con el umbral. Un reflejo aislado no
    # cambia el resultado.
    def decide(self, threshold: float, force: bool = False) -> StabilizedDecision | None:
        """Devuelve la decisión cuando la ventana está llena (o con ``force``, p. ej. por timeout).

        Con menos predicciones que la ventana, ``force`` produce REVIEW_REQUIRED:
        nunca se aprueba con datos insuficientes.
        """
        if not self.is_full and not force:
            return None
        scores = self.scores[-self.window:]
        n = len(scores)
        if n < self.window:
            return StabilizedDecision(DECISION_REVIEW, statistics.median(scores) if scores else None, n,
                                      (max(scores) - min(scores)) if scores else None, None, self.strategy,
                                      list(scores), f"Predicciones insuficientes ({n} de {self.window}).")
        votes = [s >= threshold for s in scores]
        if self.strategy == "mean":
            aggregated = statistics.fmean(scores)
            approved = aggregated >= threshold
        elif self.strategy == "vote":
            aggregated = statistics.median(scores)
            approved = sum(votes) > n / 2
        elif self.strategy == "consecutive":
            aggregated = statistics.median(scores)
            approved = all(votes)
            if not (all(votes) or not any(votes)):
                return self._review(scores, aggregated, votes, approved, "Las decisiones consecutivas no coinciden.")
        else:
            aggregated = statistics.median(scores)
            approved = aggregated >= threshold
        spread = max(scores) - min(scores)
        agreement = sum(v == approved for v in votes) / n
        if spread > self.max_spread:
            return self._review(scores, aggregated, votes, approved,
                                f"Scores inestables (dispersión {spread:.2f} > {self.max_spread}).")
        if agreement < self.min_agreement:
            return self._review(scores, aggregated, votes, approved,
                                f"Solo {agreement:.0%} de los fotogramas coincide con la decisión.")
        return StabilizedDecision(DECISION_APPROVED if approved else DECISION_REJECTED, aggregated, n, spread,
                                  agreement, self.strategy, list(scores), "Predicciones consistentes.")

    def _review(self, scores, aggregated, votes, approved, reason) -> StabilizedDecision:
        agreement = sum(v == approved for v in votes) / len(scores)
        return StabilizedDecision(DECISION_REVIEW, aggregated, len(scores), max(scores) - min(scores), agreement,
                                  self.strategy, list(scores), reason)
