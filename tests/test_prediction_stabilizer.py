"""Pruebas del estabilizador de predicciones (Fase 8)."""

import pytest

from software.prediction_stabilizer import (DECISION_APPROVED, DECISION_REJECTED, DECISION_REVIEW,
                                            PredictionStabilizer, StabilizerError)


def run(scores, threshold=0.5, **kwargs):
    s = PredictionStabilizer(**kwargs)
    s.reset("INS-1")
    for v in scores:
        s.add(v, "INS-1")
    return s.decide(threshold)


def test_consistentes_altas_aprobada():
    d = run([0.9, 0.92, 0.88, 0.91, 0.9])
    assert d.decision == DECISION_APPROVED and d.aggregated_score == pytest.approx(0.9) and d.prediction_count == 5


def test_consistentes_bajas_rechazada():
    assert run([0.1, 0.12, 0.08, 0.1, 0.09]).decision == DECISION_REJECTED


def test_una_prediccion_favorable_aislada_no_aprueba():
    assert run([0.2, 0.2, 0.95, 0.2, 0.2]).decision == DECISION_REVIEW                      # dispersión alta
    assert run([0.2, 0.2, 0.95, 0.2, 0.2], max_spread=1.0).decision == DECISION_REJECTED    # la mediana la ignora


def test_inconsistentes_alrededor_del_umbral_revision():
    d = run([0.45, 0.55, 0.48, 0.56, 0.5])
    assert d.decision == DECISION_REVIEW and "coincide" in d.reason


def test_ventana_incompleta():
    s = PredictionStabilizer()
    s.reset("A")
    for v in (0.9, 0.9):
        s.add(v, "A")
    assert s.decide(0.5) is None
    forced = s.decide(0.5, force=True)
    assert forced.decision == DECISION_REVIEW and "insuficientes" in forced.reason


def test_no_mezcla_inspecciones_y_reinicio():
    s = PredictionStabilizer()
    s.reset("A")
    s.add(0.9, "A")
    with pytest.raises(StabilizerError):
        s.add(0.9, "B")                 # predicción tardía de otra inspección
    s.reset("B")
    assert s.scores == [] and s.inspection_id == "B"


@pytest.mark.parametrize("strategy,scores,expected", [
    ("mean", [0.6, 0.62, 0.58, 0.61, 0.6], DECISION_APPROVED),
    ("vote", [0.6, 0.62, 0.58, 0.61, 0.6], DECISION_APPROVED),
    ("consecutive", [0.6, 0.62, 0.58, 0.61, 0.6], DECISION_APPROVED),
    ("consecutive", [0.6, 0.62, 0.48, 0.61, 0.6], DECISION_REVIEW),
])
def test_estrategias(strategy, scores, expected):
    assert run(scores, strategy=strategy).decision == expected


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        PredictionStabilizer(strategy="moda")
    with pytest.raises(ValueError):
        PredictionStabilizer(window=0)
    s = PredictionStabilizer()
    s.reset("A")
    with pytest.raises(StabilizerError):
        s.add(float("nan"), "A")
