"""Pruebas de la infraestructura de entrenamiento (software/train.py).

No se ejecuta ningún entrenamiento completo: solo la prueba técnica con
pocos lotes y datos sintéticos o temporales.
"""

import keras
import pytest

from software import config
from software import data_pipeline as dp
from software import train


def test_hiperparametros_de_la_fase_5():
    hp = train.hyperparameters()
    assert hp["image_size"] == [128, 128]
    assert (hp["batch_size"], hp["epochs"], hp["learning_rate"], hp["dropout_rate"]) == (32, 30, 0.001, 0.3)
    assert hp["random_seed"] == 42 and hp["decision_threshold"] == 0.5


def test_rutas_relativas_al_proyecto():
    for path in (config.MODEL_PATH, config.MODEL_METADATA_PATH, config.TRAIN_SPLIT_PATH,
                 config.VALIDATION_SPLIT_PATH, config.TEST_SPLIT_PATH, config.REPORTS_PATH,
                 config.MODEL_REPORTS_DIR, config.EXPERIMENTS_DIR):
        assert path.is_relative_to(config.PROJECT_ROOT)


def test_callbacks_solo_monitorean_validacion(tmp_path):
    cbs = train.build_callbacks(tmp_path / "run", tmp_path / "ckpt" / "best.keras", use_tensorboard=False)
    tipos = {type(c).__name__ for c in cbs}
    assert tipos == {"EarlyStopping", "ModelCheckpoint", "ReduceLROnPlateau", "CSVLogger"}
    for c in cbs:
        if hasattr(c, "monitor"):
            assert c.monitor.startswith("val_")
    early = next(c for c in cbs if isinstance(c, keras.callbacks.EarlyStopping))
    assert early.restore_best_weights


def test_semillas_reproducibles():
    train.set_seeds(7)
    a = keras.random.uniform((3,), seed=None)
    train.set_seeds(7)
    b = keras.random.uniform((3,), seed=None)
    assert a.numpy().tolist() == b.numpy().tolist()


def test_datos_sinteticos_en_memoria():
    ds = train.synthetic_dataset(n=6, batch_size=4)
    shapes = [tuple(x.shape) for x, _ in ds]
    assert shapes == [(4, 128, 128, 3), (2, 128, 128, 3)]


def test_smoke_test_con_dataset_vacio(monkeypatch):
    def vacio(*args, **kwargs):
        raise dp.EmptyDatasetError("vacío")
    monkeypatch.setattr(dp, "load_split_samples", vacio)
    antes = sorted(p.name for d in config.CLASS_DIRS.values() for p in d.iterdir())
    result = train.smoke_test(write_metadata=False)
    assert result["data_source"].startswith("sintetica")
    assert result["metrics_are_valid"] is False
    assert result["backward"]["weight_tensors_changed"] == result["backward"]["weight_tensors_total"]
    assert result["backward"]["callbacks_ok"] and result["save_load_ok"]
    assert result["forward"]["valid_classification"] is False
    # Los datos sintéticos nunca se escriben en las carpetas del dataset.
    assert sorted(p.name for d in config.CLASS_DIRS.values() for p in d.iterdir()) == antes
    assert not config.MODEL_PATH.exists()


def test_smoke_test_con_imagenes_reales_temporales(monkeypatch, split_env):
    dataset_dir, splits_dir, _ = split_env
    original = dp.load_split_samples
    monkeypatch.setattr(dp, "load_split_samples", lambda names: original(names, splits_dir, dataset_dir))
    result = train.smoke_test(max_images=4, batch_size=2, write_metadata=False)
    assert result["data_source"].startswith("real")
    assert result["save_load_ok"]


def test_preflight(split_env):
    dataset_dir, splits_dir, _ = split_env
    info = train.preflight(splits_dir, dataset_dir, metadata_csv=dataset_dir / "no_existe.csv")
    assert set(info["samples"]) == {"train", "validation"}
    assert info["warnings"] == []


def test_preflight_dataset_vacio(tmp_path, manifest_writer):
    for name in ("train", "validation", "test"):
        manifest_writer(tmp_path / f"{name}.csv", [])
    with pytest.raises(dp.EmptyDatasetError):
        train.preflight(tmp_path, tmp_path)


def test_cli_sin_smoke_test_no_entrena(capsys):
    assert train.main([]) == 2
    assert "Fase 6" in capsys.readouterr().out
