import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, WebInspectionParams
from backend.main import create_app
from software import data_pipeline, model
from software.augmentation import build_augmentation
from tests.conftest import scene
from tests.test_web_backend import send, start_session


def test_preprocesamiento_coincide_con_opencv_y_carga_de_entrenamiento(tmp_path):
    from software.preprocessing import CapROI, preprocess_cap_image

    image = np.random.default_rng(2).integers(0, 256, (140, 180, 3), dtype=np.uint8)
    path = tmp_path / "tapa.png"
    assert cv2.imwrite(str(path), image)
    roi = CapROI(size_ratio=0.5)
    size = (32, 48)
    gray = cv2.cvtColor(image[35:105, 55:125], cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    expected = cv2.resize(clahe, (48, 32), interpolation=cv2.INTER_AREA) / 255
    actual = preprocess_cap_image(image, size=size, crop=roi)
    assert actual.dtype == np.float32 and actual.shape == (32, 48, 3)
    np.testing.assert_allclose(actual[:, :, 0], expected, atol=1e-7)
    np.testing.assert_array_equal(actual[:, :, 0], actual[:, :, 2])
    loaded = data_pipeline.load_image(path, "0,0,30,30", size, preprocessing=roi)
    np.testing.assert_array_equal(loaded, actual)


def test_aumento_clahe_solo_horizontal_y_fotometrico():
    augmentation = build_augmentation(normalized_input=True)
    assert [type(layer).__name__ for layer in augmentation.layers] == [
        "RandomFlip", "RandomTranslation", "RandomBrightness", "RandomContrast",
    ]
    params = augmentation.layers[1].get_config()
    assert params["height_factor"] == 0
    assert params["width_factor"] == pytest.approx(0.1)
    image = np.random.default_rng(3).random((2, 32, 32, 3), dtype=np.float32)
    augmented = np.asarray(augmentation(image, training=True))
    assert augmented.min() >= 0 and augmented.max() <= 1


def test_api_nueva_usa_clahe_y_umbral_de_defecto(tmp_path):
    from software.preprocessing import CapROI, preprocess_cap_image
    from software.predict import TaparroscaClassifier

    path = tmp_path / "modelo.keras"
    cnn = model.build_model((32, 32, 3), normalized_input=True)
    dense = cnn.layers[-1]
    kernel, bias = dense.get_weights()
    dense.set_weights([np.zeros_like(kernel), np.full_like(bias, np.log(0.2 / 0.8))])
    cnn.save(path)
    crop = CapROI(size_ratio=0.5, offset_y=0.1)
    model.write_metadata(model.build_metadata(cnn, [model.STATE_TRAINED], model_file=path.name,
                                              preprocessing=crop), path.with_name("metadata.json"))
    image = np.random.default_rng(3).integers(0, 256, (96, 120, 3), dtype=np.uint8)
    classifier = TaparroscaClassifier(path, defect_threshold=0.7)
    assert classifier.interpret(0.30).class_name == "mala"
    assert classifier.interpret(0.31).class_name == "buena"
    np.testing.assert_array_equal(classifier.prepare_input(image)[0],
                                  preprocess_cap_image(image, size=(32, 32), crop=crop))
    encoded = cv2.imencode(".png", image)[1].tobytes()
    inspection = WebInspectionParams(stabilization_ms=0.0)
    with TestClient(create_app(Settings(model_path=path, inspection=inspection, defect_threshold=0.7))) as client:
        response = client.post("/api/predict", files={"image": ("tapa.png", encoded, "image/png")})
        assert response.status_code == 200
        assert response.json()["clase"] == "Mala"
        assert response.json()["probabilidad_defecto"] == 0.8
        assert response.json()["umbral_usado"] == 0.7
        session = start_session(client)
        height, width = scene().shape[:2]
        center = (width // 2, height // 2 + int(height * crop.offset_y))
        frames = [send(client, session, scene(None if seq <= 3 else 235, center=center, seed=seq), seq)
                  for seq in range(1, 14)]
        final = [frame for frame in frames if frame["status"] == "REJECTED"]
        assert len(final) == 1, [frame["status"] for frame in frames]
        result = final[0]
        assert result["clase"] == "Mala"
        assert result["probabilidad_defecto"] == 0.8
        assert result["umbral_usado"] == 0.7
    with TestClient(create_app(Settings(model_path=path, defect_threshold=0.85))) as client:
        response = client.post("/api/predict", files={"image": ("tapa.png", encoded, "image/png")})
        assert response.json()["clase"] == "Buena"
        assert response.json()["umbral_usado"] == 0.85


def test_gradcam_guarda_un_png_con_un_lote_normalizado(tmp_path):
    from software.gradcam import save_validation_gradcam

    cnn = model.build_model((32, 32, 3), normalized_input=True)
    images = np.random.default_rng(4).random((2, 32, 32, 3), dtype=np.float32)
    path = save_validation_gradcam(cnn, images, np.array([[0], [1]]), tmp_path / "cam.png")
    assert cv2.imread(str(path)).shape[:2] == (32, 64)


def test_recorte_cuadrado_centrado_en_la_caja_de_la_tapa():
    from software.preprocessing import square_around_box

    region = np.zeros((200, 200), np.uint8)
    region[90:110, 40:80] = 255                       # "tapa" de 40x20 cerca del borde izquierdo
    out = square_around_box(region, (40, 90, 40, 20), margin=1.5)
    assert out.shape == (60, 60)
    ys, xs = np.nonzero(out == 255)
    assert abs(xs.mean() - 29.5) <= 1 and abs(ys.mean() - 29.5) <= 1   # la tapa queda centrada


def test_caja_de_presencia_solo_se_usa_con_focus_cap():
    from software.preprocessing import CapROI, preprocess_cap_image

    image = np.random.default_rng(4).integers(0, 256, (160, 160, 3), dtype=np.uint8)
    plain = CapROI(size_ratio=1.0)
    np.testing.assert_array_equal(preprocess_cap_image(image, crop=plain, cap_box=(10, 10, 30, 20)),
                                  preprocess_cap_image(image, crop=plain))
    focus = CapROI(size_ratio=1.0, focus_cap=True)
    out = preprocess_cap_image(image, crop=focus, cap_box=(10, 10, 30, 20))
    assert out.shape == (128, 128, 3) and out.dtype == np.float32
