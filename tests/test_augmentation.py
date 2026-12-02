"""Pruebas del aumento de datos (software/augmentation.py)."""

import numpy as np
import pytest

from software import config
from software import data_pipeline as dp
from software.augmentation import build_augmentation, describe_augmentation


def textured_batch(n=4, seed=0):
    return np.random.default_rng(seed).integers(30, 220, (n, 128, 128, 3)).astype(np.float32)


def test_capas_por_defecto_sin_espejos():
    names = describe_augmentation(build_augmentation())
    assert names == ["aug_rotacion", "aug_traslacion", "aug_zoom", "aug_brillo", "aug_contraste"]
    assert not config.AUG_HORIZONTAL_FLIP and not config.AUG_VERTICAL_FLIP


def test_desactivado_en_inferencia():
    aug = build_augmentation()
    x = textured_batch()
    np.testing.assert_array_equal(np.asarray(aug(x, training=False)), x)


def test_activo_en_entrenamiento_conserva_forma_y_rango():
    aug = build_augmentation()
    x = textured_batch()
    y = np.asarray(aug(x, training=True))
    assert y.shape == x.shape
    assert not np.array_equal(y, x)
    assert y.min() >= 0.0 and y.max() <= 255.0          # sigue en el rango sin normalizar


def test_transformaciones_suaves():
    """Una imagen uniforme debe seguir siendo casi uniforme (no se crean 'defectos')."""
    aug = build_augmentation()
    x = np.full((2, 128, 128, 3), 120.0, dtype=np.float32)
    y = np.asarray(aug(x, training=True))
    for img in y:
        assert img.std() < 1.0
        assert abs(img.mean() - 120.0) <= 0.1 * 255 + 1


def test_parametros_configurables_y_desactivables():
    assert describe_augmentation(build_augmentation(0, 0, 0, 0, 0)) == []
    assert describe_augmentation(build_augmentation(rotation=0.02, translation=0, zoom=0, brightness=0,
                                                    contrast=0)) == ["aug_rotacion"]
    con_espejo = describe_augmentation(build_augmentation(horizontal_flip=True))
    assert con_espejo[0] == "aug_espejo"


@pytest.mark.parametrize("kwargs", [{"rotation": 0.5}, {"zoom": 0.9}, {"brightness": -0.1}, {"translation": 0.6}])
def test_aumento_agresivo_rechazado(kwargs):
    with pytest.raises(ValueError):
        build_augmentation(**kwargs)


def test_etiquetas_intactas_en_entrenamiento(split_env):
    dataset_dir, splits_dir, _ = split_env
    train = dp.load_split_samples(("train",), splits_dir, dataset_dir)["train"]
    ds = dp.make_dataset(train, batch_size=2, training=True, augmentation=build_augmentation())
    labels = sorted(float(v) for _, y in ds for v in y.numpy()[:, 0])
    assert labels == sorted(float(s.label) for s in train)
    for x, _ in ds:
        assert x.shape[1:] == (128, 128, 3)
