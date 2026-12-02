"""Pruebas de la lógica de teclado de scripts/collect_dataset.py (sin cámara ni ventanas)."""

import numpy as np
import pytest

from scripts.collect_dataset import CollectorState, draw_overlay, handle_key
from software.dataset_manager import read_image


@pytest.fixture
def state(manager):
    return CollectorState(manager, manager.next_cap_id(), "lote_01", "sin_determinar", 0.6)


@pytest.fixture
def frame(make_image):
    return make_image(1, width=640, height=480)


def press(key, frame, state):
    return handle_key(ord(key), frame, state, notes="")


def test_b_y_m_guardan_en_la_clase_correcta(state, frame, make_image):
    press("b", frame, state)
    press("n", frame, state)                       # nueva tapa
    press("2", frame, state)                       # defecto 2 = grieta
    press("M", make_image(2, width=640, height=480), state)
    records = state.manager.records
    assert [(r["label"], r["cap_id"], r["defect_type"]) for r in records] == [
        ("buenas", "tapa_0001", "no_aplica"),
        ("malas", "tapa_0002", "grieta"),
    ]
    assert records[0]["roi"]                       # la ROI activa se registra
    assert len(state.session) == 2
    assert state.counts() == {"total": 2, "buenas": 1, "malas": 1}


def test_la_imagen_guardada_no_tiene_superposiciones(state, frame):
    class FakeCamera:
        index, active_backend = 0, "DSHOW"

        def get_resolution(self):
            return 640, 480

    original = frame.copy()
    draw_overlay(frame.copy(), FakeCamera(), state, 30.0)   # como en el bucle real
    press("b", frame, state)
    np.testing.assert_array_equal(frame, original)

    saved = read_image(state.manager.absolute_path(state.session[-1]))
    assert saved.shape == frame.shape
    # El panel oscurece la esquina superior izquierda de la vista; la foto guardada
    # debe conservar el brillo original (solo hay pérdidas leves de JPG).
    region = (slice(0, 100), slice(0, 300))
    assert abs(float(saved[region].mean()) - float(frame[region].mean())) < 3


def test_misma_tapa_no_puede_ser_buena_y_mala(state, frame, make_image):
    press("b", frame, state)
    press("m", make_image(2, width=640, height=480), state)
    assert state.counts()["malas"] == 0
    assert "NO GUARDADA" in state.message


def test_nueva_tapa_solo_si_la_actual_tiene_fotos(state, frame):
    press("n", frame, state)
    assert state.cap_id == "tapa_0001"
    press("b", frame, state)
    press("n", frame, state)
    assert state.cap_id == "tapa_0002"


def test_deshacer_pide_confirmacion(state, frame):
    press("b", frame, state)
    path = state.manager.absolute_path(state.session[-1])
    press("u", frame, state)
    assert state.confirm_undo
    press("x", frame, state)                       # cancela
    assert path.exists() and state.counts()["total"] == 1
    press("u", frame, state)
    press("u", frame, state)                       # confirma
    assert not path.exists() and state.counts()["total"] == 0
    assert state.session == []


def test_roi_y_salida(state, frame):
    activa = state.roi_enabled
    press("r", frame, state)
    assert state.roi_enabled is not activa
    assert press("q", frame, state) is False
    assert handle_key(27, frame, state, "") is False


def test_overlay_no_falla(state, frame):
    class FakeCamera:
        index, active_backend = 0, "DSHOW"

        def get_resolution(self):
            return 640, 480

    view = frame.copy()
    draw_overlay(view, FakeCamera(), state, 30.0)
    assert not np.array_equal(view, frame)
