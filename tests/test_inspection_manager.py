"""Pruebas de la máquina de estados de inspección (Fase 8) con secuencias SIMULADAS."""

import numpy as np
import pytest

from software import config
from software import inspection_manager as im
from software import inspection_result as ir
from software import presence_detector as pd
from software.prediction_result import error_result, prediction_result

THR = 0.6
ROI = np.zeros((64, 64, 3), np.uint8)
FRAME_MS = 33.3


def P(state=pd.PRESENT, centroid=(0.5, 0.5)):
    return pd.PresenceResult(state, centroid=centroid if state == pd.PRESENT else None)


EMPTY, PRESENT = P(pd.EMPTY), P()


class Scripted:
    """Clasificador simulado: devuelve scores en orden (o un valor fijo)."""

    def __init__(self, scores):
        self.scores = list(scores) if isinstance(scores, (list, tuple)) else None
        self.fixed = None if self.scores is not None else scores
        self.calls = 0

    def __call__(self, roi):
        self.calls += 1
        value = self.fixed if self.scores is None else self.scores.pop(0)
        if isinstance(value, str):
            return error_result(value, "simulado")
        return prediction_result(value, THR, inference_time_ms=5.0)


class Runner:
    def __init__(self, classify, **params):
        self.m = im.InspectionManager(classify, THR, "run_x", "session_x", params=im.InspectionParams(**params))
        self.t = 0.0
        self.results = []
        self.states = []

    def feed(self, presence, frames=1, ms=FRAME_MS):
        for _ in range(frames):
            self.t += ms
            r = self.m.update(presence, ROI, self.t)
            self.states.append(self.m.state)
            if r is not None:
                self.results.append(r)
        return self


def cap_cycle(runner, frames_present=60, frames_empty=20, presence=PRESENT):
    runner.feed(presence, frames_present).feed(EMPTY, frames_empty)


# 1. ROI vacía todo el tiempo
def test_roi_vacia_no_inspecciona():
    clf = Scripted(0.9)
    r = Runner(clf).feed(EMPTY, 300)
    assert r.results == [] and clf.calls == 0 and r.m.state == im.WAITING_FOR_CAP


# 2 y 3. Tapa buena y defectuosa
@pytest.mark.parametrize("score,status,approved,cls", [(0.9, ir.APPROVED, True, 1), (0.2, ir.REJECTED, False, 0)])
def test_tapa_buena_y_defectuosa(score, status, approved, cls):
    r = Runner(Scripted(score))
    cap_cycle(r)
    (res,) = r.results
    assert (res.status, res.approved, res.predicted_class) == (status, approved, cls)
    assert res.prediction_count == 5 and res.aggregated_score == pytest.approx(score)
    assert res.threshold == THR and res.inspection_id == "INS-000001" and res.session_id == "session_x"
    assert res.inspection_time_ms > config.STABILIZATION_MS and res.inference_time_ms == 5.0
    for state in (im.CAP_DETECTED, im.STABILIZING, im.CLASSIFYING, status, im.WAITING_FOR_REMOVAL):
        assert state in r.states


# 4 y 15. Permanencia prolongada: una sola inspección
def test_tapa_quieta_mucho_tiempo_una_sola_inspeccion():
    clf = Scripted(0.9)
    r = Runner(clf).feed(PRESENT, 1000)
    assert len(r.results) == 1 and clf.calls == 5 and r.m.state == im.WAITING_FOR_REMOVAL


# 5 y 6. Retirada y segunda tapa; 16. ventana reiniciada
def test_retirada_y_segunda_tapa_con_ventana_nueva():
    clf = Scripted([0.9] * 5 + [0.2] * 5)
    r = Runner(clf)
    cap_cycle(r)
    cap_cycle(r)
    a, b = r.results
    assert (a.status, b.status) == (ir.APPROVED, ir.REJECTED)
    assert a.inspection_id != b.inspection_id and b.scores == [0.2] * 5
    assert r.m.presence_cycles == 2


def test_sin_ausencia_suficiente_no_hay_segunda_inspeccion():
    r = Runner(Scripted(0.9))
    r.feed(PRESENT, 60).feed(EMPTY, 2).feed(PRESENT, 60)    # hueco de 2 fotogramas: misma tapa
    assert len(r.results) == 1


# 7. Predicciones inconsistentes
def test_predicciones_inconsistentes_revision():
    r = Runner(Scripted([0.4, 0.8, 0.45, 0.85, 0.62]))
    cap_cycle(r)
    (res,) = r.results
    assert res.status == ir.REVIEW_REQUIRED and not res.approved and res.predicted_class is None
    assert res.warnings


# 8. Aparición breve
def test_aparicion_breve_no_cuenta():
    clf = Scripted(0.9)
    r = Runner(clf).feed(PRESENT, 3).feed(EMPTY, 30)
    assert r.results == [] and clf.calls == 0 and r.m.presence_cycles == 0


# 9. Presencia insuficiente (solo "posible")
def test_presencia_insuficiente():
    r = Runner(Scripted(0.9)).feed(P(pd.POSSIBLE), 200)
    assert r.results == [] and r.m.state == im.WAITING_FOR_CAP


# 10. Desaparición antes de terminar
def test_retirada_antes_de_terminar_incompleta():
    clf = Scripted(0.9)
    r = Runner(clf, inference_interval_ms=200).feed(PRESENT, 18).feed(EMPTY, 20)
    (res,) = r.results
    assert res.status == ir.INCOMPLETE and not res.approved and res.prediction_count < 5


# 11. Error de inferencia
def test_error_de_inferencia():
    r = Runner(Scripted(config.STATUS_INFERENCE_ERROR))
    cap_cycle(r)
    (res,) = r.results
    assert res.status == ir.ERROR and not res.approved and "inferencia" in res.error_message


def test_modelo_no_disponible_detiene_el_sistema():
    clf = Scripted(config.STATUS_MODEL_UNAVAILABLE)
    r = Runner(clf)
    cap_cycle(r)
    cap_cycle(r)
    assert r.m.state == im.ERROR and len(r.results) == 1 and r.results[0].status == ir.ERROR
    assert clf.calls == 1          # detenido: no se vuelve a inferir


def test_imagenes_invalidas_seguidas_revision():
    r = Runner(Scripted(config.STATUS_INVALID_IMAGE))
    cap_cycle(r)
    assert r.results[0].status == ir.REVIEW_REQUIRED


def test_tiempo_excedido_revision():
    r = Runner(Scripted(0.9))
    r.feed(PRESENT, 10).feed(P(pd.MULTIPLE), 200)     # múltiples objetos: no se clasifica
    (res,) = r.results
    assert res.status == ir.REVIEW_REQUIRED and "excedido" in res.error_message
    assert "Múltiples objetos en la ROI." in res.warnings


def test_movimiento_reinicia_la_estabilizacion():
    clf = Scripted(0.9)
    r = Runner(clf)
    r.feed(PRESENT, 10)
    for i in range(30):                                # se desplaza en cada fotograma
        r.feed(P(centroid=(0.3 + 0.02 * (i % 2) * 5, 0.5)))
    assert clf.calls == 0 and r.results == []


def test_tiempo_real_y_no_solo_fotogramas():
    """A 200 FPS, 5 fotogramas son 25 ms: no basta para iniciar (mínimo 150 ms)."""
    r = Runner(Scripted(0.9))
    r.feed(PRESENT, 6, ms=5)
    assert r.m.state == im.WAITING_FOR_CAP
    r.feed(PRESENT, 30, ms=5)
    assert r.m.state != im.WAITING_FOR_CAP


def test_pausa_cancela_y_reanuda_sin_duplicar():
    clf = Scripted(0.9)
    r = Runner(clf, inference_interval_ms=200).feed(PRESENT, 15)
    res = r.m.pause(r.t)
    assert res.status == ir.INCOMPLETE and "pausa" in res.error_message and r.m.state == im.PAUSED
    r.feed(PRESENT, 30)
    assert r.m.state == im.PAUSED                       # en pausa no se procesa
    r.m.resume()
    r.feed(PRESENT, 100)
    assert r.m.state == im.WAITING_FOR_REMOVAL and len(r.results) == 0   # la misma tapa no se reinspecciona
    r.feed(EMPTY, 20).feed(PRESENT, 60)
    assert len(r.results) == 1


def test_modo_solo_presencia_cuenta_ciclos_sin_inspecciones():
    m = im.InspectionManager(None, None)
    t = 0.0
    for presence, n in ((PRESENT, 40), (EMPTY, 20), (PRESENT, 40), (EMPTY, 20)):
        for _ in range(n):
            t += FRAME_MS
            assert m.update(presence, ROI, t) is None
    assert m.presence_cycles == 2


def test_recalibrar_durante_inspeccion_no_se_permite():
    r = Runner(Scripted(0.9), inference_interval_ms=500).feed(PRESENT, 15)
    with pytest.raises(RuntimeError):
        r.m.reset_after_calibration()
