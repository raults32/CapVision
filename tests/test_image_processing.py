"""Pruebas de software/image_processing.py con matrices NumPy (sin cámara)."""

import numpy as np
import pytest

from software import image_processing as ip


def make_bgr(height=720, width=1280):
    """Imagen BGR sintética con un gradiente para detectar recortes incorrectos."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = 255                                    # canal B
    image[..., 1] = (np.arange(width) % 256)[None, :]      # G varía con x
    image[..., 2] = (np.arange(height) % 256)[:, None]     # R varía con y
    return image


# --- Validación --------------------------------------------------------------

@pytest.mark.parametrize("shape", [(10, 10), (10, 10, 1), (10, 10, 3), (10, 10, 4)])
def test_imagenes_validas(shape):
    assert ip.is_valid_image(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("value", [
    None,
    "imagen.jpg",
    np.zeros((0, 0, 3), dtype=np.uint8),           # vacía
    np.zeros((10, 10, 3), dtype=np.float32),       # tipo incorrecto
    np.zeros((10, 10, 2), dtype=np.uint8),         # canales no soportados
    np.zeros((10,), dtype=np.uint8),               # 1D
])
def test_imagenes_invalidas(value):
    assert not ip.is_valid_image(value)
    with pytest.raises(ip.ImageError):
        ip.validate_image(value)


def test_mensaje_de_fotograma_vacio_en_espanol():
    with pytest.raises(ip.ImageError, match="vacía"):
        ip.validate_image(None)


# --- ROI ----------------------------------------------------------------------

@pytest.mark.parametrize("height,width", [(720, 1280), (480, 640), (1080, 1920), (600, 600), (1280, 720)])
def test_roi_centrada_y_dentro_de_limites(height, width):
    x, y, w, h = ip.compute_centered_roi((height, width, 3), 0.6)
    assert w == h == int(min(height, width) * 0.6)
    assert 0 <= x and 0 <= y and x + w <= width and y + h <= height
    # centrada (tolerancia de 1 px por división entera)
    assert abs((x + w / 2) - width / 2) <= 1
    assert abs((y + h / 2) - height / 2) <= 1


def test_roi_proporcion_completa_ocupa_lado_menor():
    assert ip.compute_centered_roi((480, 640), 1.0) == (80, 0, 480, 480)


@pytest.mark.parametrize("ratio", [0, -0.5, 1.5])
def test_roi_proporcion_invalida(ratio):
    with pytest.raises(ValueError):
        ip.compute_centered_roi((480, 640, 3), ratio)


def test_clamp_rect_ajusta_rectangulo_fuera_de_la_imagen():
    assert ip.clamp_rect((-10, -10, 50, 50), (20, 30)) == (0, 0, 30, 20)
    x, y, w, h = ip.clamp_rect((25, 15, 100, 100), (20, 30))
    assert x + w <= 30 and y + h <= 20


# --- Recorte --------------------------------------------------------------------

def test_recorte_correcto_y_sin_modificar_original():
    image = make_bgr(480, 640)
    original = image.copy()
    roi = (100, 50, 200, 150)
    crop = ip.crop_roi(image, roi)

    assert crop.shape == (150, 200, 3)
    np.testing.assert_array_equal(crop, image[50:200, 100:300])
    crop[:] = 0                                  # modificar el recorte...
    np.testing.assert_array_equal(image, original)  # ...no altera el original


# --- Redimensionado y color ----------------------------------------------------

@pytest.mark.parametrize("size", [(224, 224), (100, 50), (1000, 2000)])
def test_redimensionado(size):
    out = ip.resize_image(make_bgr(480, 640), size)
    assert out.shape == (size[0], size[1], 3)
    assert out.dtype == np.uint8


def test_redimensionado_tamano_invalido():
    with pytest.raises(ValueError):
        ip.resize_image(make_bgr(10, 10), (0, 10))


def test_bgr_a_rgb_intercambia_canales():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[..., 0] = 10   # B
    image[..., 2] = 200  # R
    rgb = ip.bgr_to_rgb(image)
    assert rgb[0, 0].tolist() == [200, 0, 10]
    assert image[0, 0].tolist() == [10, 0, 200]   # original intacto


@pytest.mark.parametrize("shape", [(5, 5), (5, 5, 4)])
def test_bgr_a_rgb_gris_y_bgra(shape):
    assert ip.bgr_to_rgb(np.zeros(shape, dtype=np.uint8)).shape == (5, 5, 3)


def test_preparar_para_modelo_con_roi():
    image = make_bgr(720, 1280)
    roi = ip.compute_centered_roi(image.shape, 0.6)
    out = ip.prepare_for_model(image, roi, size=(224, 224))
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8          # sin normalizar
    assert out[..., 2].min() == 255       # canal B original quedó en posición RGB[2]
