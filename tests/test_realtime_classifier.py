"""Pruebas de la integración en tiempo real (Fase 8): fuente simulada + detector + modelo SINTÉTICO.

Nada aquí mide exactitud: el modelo sintético responde al brillo y las escenas
son dibujos. Se comprueban el flujo, el conteo, los errores y la liberación.
"""

import json

import cv2
import numpy as np
import pytest

from conftest import scene
from software import config
from software import inspection_manager as im
from software import inspection_result as ir
from software.camera import CameraError
from software.predict import TaparroscaClassifier
from software.prediction_result import prediction_result
from software.realtime_classifier import RealtimeError, RealtimeInspector, VideoSource
from software.session_manager import SessionManager

FRAME_MS = 33.3


class FakeSource:
    """Fuente simulada: lista de fotogramas con tiempo a 30 FPS; ``CameraError`` si se indica."""

    is_live = True

    def __init__(self, frames, fail_at=None):
        self.frames = list(frames)
        self.fail_at = fail_at
        self.i = 0
        self.opened = self.released = False

    def open(self):
        self.opened = True

    def read(self):
        if self.fail_at is not None and self.i >= self.fail_at:
            raise CameraError("simulada: cámara desconectada")
        if self.i >= len(self.frames):
            self.i += 1
            return None, self.i * FRAME_MS
        frame = self.frames[self.i]
        self.i += 1
        return frame, self.i * FRAME_MS

    @property
    def finished(self):
        return self.i > len(self.frames)

    def release(self):
        self.released = True

    def describe(self):
        return {"mode": "simulado"}


class CountingClassifier:
    """Envuelve el clasificador para contar llamadas a la red."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def load(self):
        return self.inner.load()

    def predict_array(self, image, roi=None):
        self.calls += 1
        return self.inner.predict_array(image, roi)


def frames(*parts):
    out = []
    for value, n in parts:
        out += [scene(value, seed=len(out) + k) for k in range(n)]
    return out


CALIB = (None, 15)
# Tras calibrar se exige ver la ROI vacía >= MIN_ABSENCE_MS (300 ms ≈ 10 fotogramas) antes de inspeccionar.
PRE = (None, 15)
GOOD, BAD = 235, 15        # con el modelo sintético: tapa clara -> score alto, oscura -> bajo


@pytest.fixture
def model_path(inference_model):
    # Umbral 0.45 para el modelo sintético con ROI 144x144 y disco de radio 40.
    return inference_model(decision_threshold=0.45, companions=False)


def make(tmp_path, source, model_path=None, session=True, classifier=None):
    clf = classifier or (CountingClassifier(TaparroscaClassifier(model_path, check_quality=False)) if model_path else None)
    insp = RealtimeInspector(source, clf, calibration_dir=tmp_path / "calib")
    insp.start()
    if session:
        insp.attach_session(SessionManager(tmp_path / "sessions", insp.session_config()))
    return insp


def run_all(insp, limit=5000):
    results = []
    for _ in range(limit):
        report = insp.step()
        if report.result is not None:
            results.append(report.result)
        if report.frame is None and (insp.source.finished or not insp.running):
            break
    return results


def calibrate_from_source(insp):
    return insp.calibrate(15)


def test_roi_vacia_sin_inferencias(tmp_path, model_path):
    src = FakeSource(frames(CALIB, (None, 200)))
    insp = make(tmp_path, src, model_path)
    calibrate_from_source(insp)
    assert run_all(insp) == [] and insp.classifier.calls == 0
    assert insp.manager.state == im.WAITING_FOR_CAP


def test_tapa_buena_y_mala_una_inspeccion_cada_una(tmp_path, model_path):
    src = FakeSource(frames(CALIB, PRE, (GOOD, 80), (None, 20), (BAD, 80), (None, 20)))
    insp = make(tmp_path, src, model_path)
    calibrate_from_source(insp)
    results = run_all(insp)
    assert [r.status for r in results] == [ir.APPROVED, ir.REJECTED]
    assert [r.approved for r in results] == [True, False]
    assert insp.classifier.calls == 10            # 5 por tapa, nunca con la ROI vacía
    summary = insp.close()
    assert summary["approved"] == 1 and summary["rejected"] == 1 and summary["valid_decisions"] == 2
    assert summary["approval_rate"] == 0.5 and "accuracy" not in summary
    lines = (insp.session.path / "inspections.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["inspection_id"] for x in lines] == ["INS-000001", "INS-000002"]
    assert src.released


def test_sin_calibrar_no_inspecciona(tmp_path, model_path):
    insp = make(tmp_path, FakeSource(frames((GOOD, 100))), model_path)
    assert run_all(insp) == [] and insp.classifier.calls == 0


def test_desconexion_de_camara_durante_inspeccion(tmp_path, model_path):
    src = FakeSource(frames(CALIB, PRE, (GOOD, 100)), fail_at=15 + 15 + 14)
    insp = make(tmp_path, src, model_path)
    calibrate_from_source(insp)
    results = run_all(insp)
    assert insp.manager.state == im.ERROR and not insp.running and "desconectada" in insp.camera_error
    assert all(not r.approved for r in results)
    assert any("desconectada" in e for e in insp.session.errors)
    insp.close()
    assert src.released


def test_modelo_inexistente_no_inicia(tmp_path):
    src = FakeSource([])
    with pytest.raises(RealtimeError, match="Modelo no disponible"):
        RealtimeInspector(src, TaparroscaClassifier(tmp_path / "no.keras")).start()
    assert not src.opened


def test_modelo_no_entrenado_no_inicia(tmp_path, inference_model):
    path = inference_model(trained=False, states=["construido"])
    with pytest.raises(RealtimeError):
        RealtimeInspector(FakeSource([]), TaparroscaClassifier(path, allow_untrained=True)).start()


def test_cierre_durante_inspeccion_la_marca_incompleta(tmp_path, model_path):
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 14))), model_path)
    calibrate_from_source(insp)
    for _ in range(15 + 14):
        insp.step()
    assert insp.manager.is_active
    summary = insp.close()
    assert summary["incomplete"] == 1 and summary["approved"] == 0
    assert (insp.session.path / "summary.json").is_file()


def test_evidencia_solo_cuando_se_pide(tmp_path, model_path):
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 80), (None, 20))), model_path)
    calibrate_from_source(insp)
    run_all(insp)
    assert not (insp.session.path / "evidence").exists()          # nada automático
    path = insp.save_evidence()
    assert path.is_file() and "INS-000001_APPROVED" in path.name
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == insp.last_frame.shape                    # fotograma completo, sin superposición


def test_recalibrar_con_tapa_en_la_roi_se_rechaza(tmp_path, model_path):
    from software.presence_detector import CalibrationError
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 200))), model_path)
    calibrate_from_source(insp)
    for _ in range(15 + 14):
        insp.step()
    with pytest.raises(CalibrationError):
        insp.calibrate()


def test_pausa_desde_el_inspector(tmp_path, model_path):
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 200))), model_path)
    calibrate_from_source(insp)
    for _ in range(15 + 14):
        insp.step()
    assert insp.toggle_pause() is True and insp.session.counts[ir.INCOMPLETE] == 1
    assert insp.toggle_pause() is False and insp.manager.state == im.WAITING_FOR_REMOVAL


def test_calibracion_se_reutiliza_en_otra_ejecucion(tmp_path, model_path):
    insp = make(tmp_path, FakeSource(frames(CALIB)), model_path, session=False)
    calibrate_from_source(insp)
    insp.close()
    again = make(tmp_path, FakeSource(frames(PRE, (GOOD, 80), (None, 20))), model_path, session=False)
    assert [r.status for r in run_all(again)] == [ir.APPROVED]


def test_modo_solo_presencia(tmp_path):
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 60), (None, 20), (BAD, 60), (None, 20))))
    calibrate_from_source(insp)
    assert run_all(insp) == [] and insp.manager.presence_cycles == 2
    assert insp.close()["total_inspections"] == 0


def test_resultados_de_otra_inspeccion_no_se_mezclan(tmp_path):
    """El clasificador devuelve un score distinto por tapa; cada inspección solo ve los suyos."""
    scores = iter([0.9] * 5 + [0.1] * 5)

    class Fake:
        def load(self):
            class Info:
                trained, threshold, model_version, model_status = True, 0.5, "fake", None
                model_path, input_height, input_width, input_channels = "fake", 32, 32, 3
            return Info()

        def predict_array(self, image, roi=None):
            return prediction_result(next(scores), 0.5, inference_time_ms=1.0)

    insp = make(tmp_path, FakeSource(frames(CALIB, PRE, (GOOD, 80), (None, 20), (GOOD, 80), (None, 20))),
                classifier=Fake())
    calibrate_from_source(insp)
    a, b = run_all(insp)
    assert a.scores == [0.9] * 5 and b.scores == [0.1] * 5


# -- Video pregrabado ---------------------------------------------------------

def write_video(path, parts, fps=30):
    seq = frames(*parts)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (seq[0].shape[1], seq[0].shape[0]))
    for f in seq:
        writer.write(f)
    writer.release()
    return path


def test_video_respeta_el_tiempo_del_video(tmp_path):
    path = write_video(tmp_path / "v.avi", [(None, 10)], fps=10)
    src = VideoSource(path)
    src.open()
    times = [src.read()[1] for _ in range(3)]
    assert times == pytest.approx([0, 100, 200])
    while not src.finished:
        src.read()
    src.release()
    with pytest.raises(RealtimeError):
        VideoSource(tmp_path / "no.avi").open()


def test_cli_video_completo(tmp_path, model_path, monkeypatch, capsys):
    from scripts import live_inspection as li
    monkeypatch.setattr(config, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path / "calib")
    video = write_video(tmp_path / "prueba.avi", [CALIB, PRE, (GOOD, 80), (None, 20), (BAD, 80), (None, 20)])
    code = li.main(["--video", str(video), "--model", str(model_path), "--calibrate", "--no-display"])
    out = capsys.readouterr().out
    assert code == 0 and "INS-000001: APPROVED" in out and "INS-000002: REJECTED" in out
    (session,) = (tmp_path / "sessions").glob("session_*")
    assert {p.name for p in session.iterdir()} == {"session_config.json", "inspections.csv", "inspections.jsonl",
                                                    "summary.json"}
    cfg = json.loads((session / "session_config.json").read_text(encoding="utf-8"))
    assert cfg["source"]["mode"] == "video_pregrabado" and cfg["model"]["threshold"] == 0.45


def test_cli_sin_modelo_sugiere_solo_presencia(tmp_path, capsys):
    from scripts import live_inspection as li
    video = write_video(tmp_path / "p.avi", [(None, 5)])
    assert li.main(["--video", str(video), "--model", str(tmp_path / "no.keras"), "--no-display", "--no-session"]) == 1
    assert "--presence-only" in capsys.readouterr().err


def test_dibujo_sobre_copia(tmp_path, model_path):
    from scripts.live_inspection import draw_live
    insp = make(tmp_path, FakeSource(frames(CALIB, PRE)), model_path, session=False)
    calibrate_from_source(insp)
    report = insp.step()
    original = report.frame.copy()
    canvas = draw_live(report.frame, report, insp, show_roi=True)
    np.testing.assert_array_equal(report.frame, original)
    assert canvas.shape == original.shape and not np.array_equal(canvas, original)
    hidden = draw_live(report.frame, report, insp, show_roi=False)
    assert insp.roi == report.roi and not np.array_equal(canvas, hidden)    # ocultar no cambia la ROI usada
