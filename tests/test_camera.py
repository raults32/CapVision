"""Pruebas de software/camera.py.

Las pruebas automatizadas usan un simulador de ``cv2.VideoCapture`` y no
necesitan una cámara física. La prueba marcada como ``hardware`` usa la cámara
real y se ejecuta solo con:  python -m pytest -m hardware
"""

from datetime import datetime

import cv2
import numpy as np
import pytest

from software import camera as cam
from software import config
from software.image_processing import compute_centered_roi


class FakeCapture:
    """Simulador de cv2.VideoCapture controlado por las pruebas."""

    def __init__(self, opened=True, frames=None, fps=30.0, size=(1280, 720)):
        self.opened = opened
        self.frames = list(frames) if frames is not None else None
        self.fps = fps
        self.size = size
        self.released = False
        self.props = {}

    def isOpened(self):
        return self.opened and not self.released

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.size[0]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.size[1]
        return 0.0

    def read(self):
        if self.frames is None:  # entrega siempre una imagen del tamaño configurado
            return True, np.full((self.size[1], self.size[0], 3), 120, dtype=np.uint8)
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        return (frame is not None), frame

    def release(self):
        self.released = True


def factory_for(captures_by_backend):
    """Crea una fábrica que devuelve un FakeCapture distinto según el backend."""
    created = []

    def factory(index, api):
        capture = captures_by_backend.get(api, FakeCapture(opened=False))
        created.append((index, api, capture))
        return capture

    factory.created = created
    return factory


# --- Inicialización y apertura -----------------------------------------------

def test_importar_no_abre_camara_ni_ventanas():
    manager = cam.CameraManager(capture_factory=factory_for({}))
    assert not manager.is_open
    assert manager.index == config.CAMERA_INDEX
    assert manager.requested_size == (config.CAMERA_WIDTH, config.CAMERA_HEIGHT)


def test_apertura_con_backend_principal():
    fake = FakeCapture()
    manager = cam.CameraManager(backend="DSHOW", capture_factory=factory_for({cv2.CAP_DSHOW: fake}))
    manager.open()
    assert manager.is_open
    assert manager.active_backend == "DSHOW"
    assert manager.get_resolution() == (1280, 720)
    assert fake.props[cv2.CAP_PROP_FRAME_WIDTH] == config.CAMERA_WIDTH


def test_usa_backend_alternativo_si_falla_el_principal():
    dshow = FakeCapture(opened=False)
    msmf = FakeCapture()
    manager = cam.CameraManager(
        backend="DSHOW", fallback_backends=("MSMF",),
        capture_factory=factory_for({cv2.CAP_DSHOW: dshow, cv2.CAP_MSMF: msmf}),
    )
    manager.open()
    assert manager.active_backend == "MSMF"
    assert dshow.released


def test_camara_ocupada_abre_sin_imagen_y_se_prueba_otro_backend():
    ocupada = FakeCapture(frames=[])      # isOpened True pero read() falla
    manager = cam.CameraManager(
        backend="DSHOW", fallback_backends=("MSMF",),
        capture_factory=factory_for({cv2.CAP_DSHOW: ocupada, cv2.CAP_MSMF: FakeCapture()}),
    )
    manager.open()
    assert manager.active_backend == "MSMF"
    assert ocupada.released


def test_camara_no_encontrada_lanza_error_en_espanol():
    manager = cam.CameraManager(index=7, capture_factory=factory_for({}))
    with pytest.raises(cam.CameraError, match="No se pudo abrir la cámara con índice 7"):
        manager.open()
    assert not manager.is_open
    assert not manager.is_available()


def test_error_de_opencv_al_abrir_se_gestiona():
    def factory(index, api):
        raise cv2.error("fallo simulado")

    manager = cam.CameraManager(fallback_backends=(), capture_factory=factory)
    with pytest.raises(cam.CameraError, match="error de OpenCV"):
        manager.open()


@pytest.mark.parametrize("kwargs", [{"index": -1}, {"backend": "V4L9"}])
def test_parametros_invalidos(kwargs):
    with pytest.raises(ValueError):
        cam.CameraManager(capture_factory=factory_for({}), **kwargs)


def test_cambiar_indice_reabre_la_camara():
    fake0, fake1 = FakeCapture(), FakeCapture(size=(640, 480))

    def factory(index, api):
        return fake0 if index == 0 else fake1

    manager = cam.CameraManager(index=0, fallback_backends=(), capture_factory=factory)
    manager.open()
    manager.set_camera_index(1)
    assert fake0.released
    assert manager.index == 1 and manager.is_open
    assert manager.get_resolution() == (640, 480)


# --- Resolución y FPS ----------------------------------------------------------

def test_resolucion_real_distinta_de_la_solicitada():
    fake = FakeCapture(size=(640, 480))   # la cámara ignora 1280x720
    manager = cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: fake}))
    manager.open()
    assert manager.get_resolution() == (640, 480)
    assert not manager.resolution_matches_request()


def test_fps_no_disponibles_devuelve_none():
    manager = cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: FakeCapture(fps=0)}))
    manager.open()
    assert manager.get_fps() is None


def test_fps_disponibles():
    manager = cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: FakeCapture(fps=30)}))
    manager.open()
    assert manager.get_fps() == 30.0


# --- Lectura y desconexión -------------------------------------------------------

def test_leer_sin_abrir_lanza_error():
    with pytest.raises(cam.CameraError, match="no está abierta"):
        cam.CameraManager(capture_factory=factory_for({})).read()


def test_fotograma_actual_es_copia():
    manager = cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: FakeCapture()}))
    manager.open()
    frame = manager.read()
    copia = manager.current_frame
    copia[:] = 0
    assert frame.max() == 120


def test_fallo_aislado_devuelve_none_y_desconexion_lanza_error():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    vacio = np.zeros((0, 0, 3), dtype=np.uint8)
    fake = FakeCapture(frames=[frame, None, frame] + [vacio] * 3)
    manager = cam.CameraManager(max_read_failures=3, capture_factory=factory_for({cv2.CAP_DSHOW: fake}))
    manager.open()                       # consume el primer fotograma
    assert manager.read() is None        # fallo aislado
    assert manager.read() is not None    # se recupera y reinicia el contador
    assert manager.read() is None
    assert manager.read() is None
    with pytest.raises(cam.CameraError, match="dejó de entregar imágenes"):
        manager.read()
    assert fake.released and not manager.is_open


# --- Liberación de recursos ---------------------------------------------------------

def test_release_es_idempotente():
    fake = FakeCapture()
    manager = cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: fake}))
    manager.open()
    manager.release()
    manager.release()
    assert fake.released and not manager.is_open


def test_context_manager_libera_aunque_haya_excepcion():
    fake = FakeCapture()
    with pytest.raises(RuntimeError):
        with cam.CameraManager(capture_factory=factory_for({cv2.CAP_DSHOW: fake})) as manager:
            manager.open()
            raise RuntimeError("error simulado")
    assert fake.released


# --- Nombres y guardado ------------------------------------------------------------

def test_nombre_de_captura_con_fecha_y_hora(tmp_path):
    stem = cam.build_capture_stem(tmp_path, now=datetime(2026, 12, 1, 22, 15, 0))
    assert stem == "captura_20261201_221500"


def test_nombres_unicos_en_el_mismo_segundo(tmp_path):
    now = datetime(2026, 12, 1, 22, 15, 0)
    (tmp_path / "captura_20261201_221500.jpg").write_bytes(b"x")
    (tmp_path / "captura_20261201_221500_01_roi.jpg").write_bytes(b"x")
    assert cam.build_capture_stem(tmp_path, now=now) == "captura_20261201_221500_02"


def test_guardar_original_y_roi_sin_superposiciones(tmp_path):
    frame = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    original = frame.copy()
    roi = compute_centered_roi(frame.shape, 0.5)
    manager = cam.CameraManager(capture_factory=factory_for({}))
    destino = tmp_path / "nueva" / "carpeta"           # carpeta inexistente

    saved = manager.save_capture(frame, roi, directory=destino)

    assert [p.name.endswith("_roi.jpg") for p in saved] == [False, True]
    assert all(p.is_file() and p.stat().st_size > 0 for p in saved)
    np.testing.assert_array_equal(frame, original)     # no se modificó el fotograma
    full = cv2.imread(str(saved[0]))
    crop = cv2.imread(str(saved[1]))
    assert full.shape == frame.shape
    assert crop.shape == (roi[3], roi[2], 3)


def test_capturas_consecutivas_no_se_sobrescriben(tmp_path):
    frame = np.full((50, 50, 3), 80, dtype=np.uint8)
    manager = cam.CameraManager(capture_factory=factory_for({}))
    primeros = manager.save_capture(frame, directory=tmp_path)
    segundos = manager.save_capture(frame, directory=tmp_path)
    assert primeros[0] != segundos[0]
    assert len(list(tmp_path.glob("*.jpg"))) == 2


def test_guardar_png_conserva_pixeles_exactos(tmp_path):
    frame = np.random.default_rng(1).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    path = cam.save_image(frame, tmp_path / "prueba.png")
    np.testing.assert_array_equal(cv2.imread(str(path)), frame)


def test_guardar_en_ruta_con_acentos(tmp_path):
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    path = cam.save_image(frame, tmp_path / "pruebas_cámara_ñ" / "img.jpg")
    assert path.is_file()


def test_no_sobrescribe_archivo_existente(tmp_path):
    destino = tmp_path / "existe.jpg"
    destino.write_bytes(b"original")
    with pytest.raises(cam.CaptureSaveError, match="ya existe"):
        cam.save_image(np.zeros((5, 5, 3), dtype=np.uint8), destino)
    assert destino.read_bytes() == b"original"


def test_error_al_crear_carpeta(tmp_path):
    archivo = tmp_path / "no_es_carpeta"
    archivo.write_bytes(b"x")
    manager = cam.CameraManager(capture_factory=factory_for({}))
    with pytest.raises(cam.CaptureSaveError):
        manager.save_capture(np.zeros((5, 5, 3), dtype=np.uint8), directory=archivo)


def test_guardar_sin_fotograma_lanza_error(tmp_path):
    manager = cam.CameraManager(capture_factory=factory_for({}))
    with pytest.raises(ValueError):
        manager.save_capture(directory=tmp_path)   # no hay fotograma actual


# --- Prueba con hardware real (manual) --------------------------------------------

@pytest.mark.hardware
def test_camara_real_captura_y_guarda(tmp_path):
    """Requiere una cámara física. Ejecutar con: python -m pytest -m hardware"""
    with cam.CameraManager() as manager:
        if not manager.is_available():
            pytest.skip("No hay cámara disponible en el índice configurado.")
        manager.open()
        frames = [manager.read() for _ in range(10)]
        assert any(f is not None for f in frames)
        roi = compute_centered_roi(manager.current_frame.shape)
        saved = manager.save_capture(roi=roi, directory=tmp_path)
        assert len(saved) == 2 and all(p.is_file() for p in saved)
    assert not manager.is_open
