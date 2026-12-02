"""Pruebas del detector de presencia (Fase 8) con escenas SIMULADAS."""

import cv2
import numpy as np
import pytest

from conftest import SCENE_H, SCENE_W, scene
from software import image_processing as ip
from software import presence_detector as pd

ROI = ip.compute_inspection_roi((SCENE_H, SCENE_W, 3), 0.6, 0.0, 0.0, None)   # (88, 48, 144, 144)
CX, CY = SCENE_W // 2, SCENE_H // 2


def roi_of(frame):
    return ip.crop_roi(frame, ROI)


@pytest.fixture
def detector():
    d = pd.PresenceDetector()
    d.calibrate([roi_of(scene(seed=i)) for i in range(15)], ROI, (SCENE_H, SCENE_W))
    return d


def test_sin_calibrar_no_detecta():
    r = pd.PresenceDetector().detect(roi_of(scene(200)))
    assert r.state == pd.UNCALIBRATED and not r.is_present


def test_roi_vacia(detector):
    for seed in range(20, 30):
        assert detector.detect(roi_of(scene(seed=seed))).state == pd.EMPTY


@pytest.mark.parametrize("value", [230, 20])   # tapa clara y tapa oscura
def test_tapa_centrada_presente(detector, value):
    r = detector.detect(roi_of(scene(value)))
    assert r.state == pd.PRESENT and r.objects == 1
    assert r.centroid == pytest.approx((0.5, 0.5), abs=0.05)
    assert 0.15 < r.object_area_ratio < 0.35 and r.time_ms > 0


def test_tapa_deformada_no_circular_tambien_es_presencia(detector):
    def blob(frame):
        pts = np.array([[CX - 40, CY - 20], [CX + 35, CY - 35], [CX + 25, CY + 30], [CX - 30, CY + 38]], np.int32)
        cv2.fillPoly(frame, [pts], (210, 210, 210))
    assert detector.detect(roi_of(scene(extra=blob))).state == pd.PRESENT


def test_objeto_pequeno_es_posible(detector):
    assert detector.detect(roi_of(scene(220, radius=12))).state == pd.POSSIBLE


def test_objeto_tocando_el_borde_es_posible(detector):
    r = detector.detect(roi_of(scene(220, center=(ROI[0] + 10, CY))))
    assert r.state == pd.POSSIBLE and "borde" in r.reason


def test_multiples_objetos(detector):
    def two(frame):
        cv2.circle(frame, (CX - 38, CY), 24, (220, 220, 220), -1)
        cv2.circle(frame, (CX + 38, CY), 24, (220, 220, 220), -1)
    r = detector.detect(roi_of(scene(extra=two)))
    assert r.state == pd.MULTIPLE and r.objects >= 2


def test_cambio_moderado_de_iluminacion_no_inventa_una_tapa(detector):
    brighter = np.clip(scene(seed=40).astype(np.float32) * 1.35, 0, 255).astype(np.uint8)
    assert detector.detect(roi_of(brighter)).state == pd.EMPTY


def test_cambio_brusco_de_la_escena_es_ambiguo(detector):
    def flash(frame):
        frame[:] = 0
        frame[:, : SCENE_W // 2] = 255
        cv2.circle(frame, (CX, CY), 60, (30, 30, 30), -1)
    r = detector.detect(roi_of(scene(extra=flash)))
    assert r.state in (pd.AMBIGUOUS, pd.MULTIPLE) and r.state != pd.PRESENT


def test_calibracion_rechaza_movimiento():
    frames = [roi_of(scene(220 if i % 2 else None, seed=i)) for i in range(15)]
    with pytest.raises(pd.CalibrationError, match="cambió"):
        pd.PresenceDetector().calibrate(frames)


def test_calibracion_rechaza_pocos_fotogramas():
    with pytest.raises(pd.CalibrationError, match="al menos"):
        pd.PresenceDetector().calibrate([roi_of(scene())])


def test_calibracion_se_guarda_y_carga(detector, tmp_path):
    detector.save(tmp_path)
    other = pd.PresenceDetector()
    assert other.load(tmp_path, ROI, (SCENE_H, SCENE_W))
    assert other.detect(roi_of(scene(230))).state == pd.PRESENT
    assert not pd.PresenceDetector().load(tmp_path, (0, 0, 50, 50), (SCENE_H, SCENE_W))   # otra ROI
    assert not pd.PresenceDetector().load(tmp_path / "no_existe")


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        pd.PresenceParams(min_area_ratio=0.9, max_area_ratio=0.5)


def test_roi_dentro_del_fotograma_y_configurable():
    assert ip.compute_inspection_roi((480, 640, 3), 0.6, 0.5, 0.5, None) == (352, 192, 288, 288)  # pegada al borde derecho
    assert ip.compute_inspection_roi((480, 640, 3), 0.6, 0, 0, (600, 400, 200, 200)) == (600, 400, 40, 80)
    x, y, w, h = ip.compute_inspection_roi((720, 1280, 3), 0.6, 0, 0, None)
    assert (w, h) == (432, 432) and x == (1280 - 432) // 2   # igual que la ROI de la recolección
    with pytest.raises(ValueError):
        ip.compute_inspection_roi((480, 640, 3), 0.6, 0, 0, (0, 0, 0, 10))
