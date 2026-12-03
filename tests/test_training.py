"""Pruebas del sistema de entrenamiento (software/train.py).

Todas usan datos SINTÉTICOS en carpetas temporales. Comprueban que el sistema
funciona; los números obtenidos no son una evaluación del clasificador.
"""

import json
import math

import keras
import pytest

from software import config
from software import data_pipeline as dp
from software import experiment_manager as em
from software import train


@pytest.fixture(scope="module")
def trained(phase6_dataset, tmp_path_factory):
    """Un entrenamiento corto (3 épocas) con validación completa del dataset."""
    experiments = tmp_path_factory.mktemp("exp_training")
    loaded = []
    original = dp.make_dataset

    def spy(samples, *args, **kwargs):              # registra qué imágenes se cargan
        loaded.extend(str(s.path) for s in samples)
        return original(samples, *args, **kwargs)

    test_hash_before = em.file_sha256(phase6_dataset / "splits" / "test.csv")
    dp.make_dataset = spy
    try:
        result = train.train_model(epochs=3, batch_size=8, name="prueba", splits_dir=phase6_dataset / "splits",
                                   dataset_dir=phase6_dataset, experiments_dir=experiments, verbose=False)
    finally:
        dp.make_dataset = original
    return {"result": result, "experiments": experiments, "loaded": loaded, "dataset": phase6_dataset,
            "test_hash_before": test_hash_before}


# --- Configuración ---------------------------------------------------------------

def test_hiperparametros_por_defecto():
    hp = train.hyperparameters()
    assert hp["image_size"] == [128, 128]
    assert (hp["batch_size"], hp["epochs"], hp["learning_rate"], hp["dropout_rate"]) == (32, 30, 0.001, 0.3)
    assert hp["random_seed"] == 42 and hp["decision_threshold"] == 0.5
    assert (hp["early_stopping_patience"], hp["reduce_lr_patience"], hp["reduce_lr_factor"]) == (7, 3, 0.5)
    assert hp["min_learning_rate"] == 1e-6


def test_hiperparametros_sobrescribibles():
    hp = train.hyperparameters(epochs=50, learning_rate=0.0005, batch_size=None)
    assert hp["epochs"] == 50 and hp["learning_rate"] == 0.0005 and hp["batch_size"] == 32


def test_argumentos_de_terminal():
    args = train.parse_args(["--epochs", "50", "--batch-size", "16", "--learning-rate", "0.001", "--name", "base"])
    assert (args.epochs, args.batch_size, args.learning_rate, args.name) == (50, 16, 0.001, "base")


def test_rutas_relativas_al_proyecto():
    for path in (config.MODEL_PATH, config.MODEL_METADATA_PATH, config.TRAIN_SPLIT_PATH,
                 config.VALIDATION_SPLIT_PATH, config.TEST_SPLIT_PATH, config.EXPERIMENTS_DIR,
                 config.CLASS_MAPPING_PATH, config.EVALUATION_SUMMARY_PATH):
        assert path.is_relative_to(config.PROJECT_ROOT)
    assert config.MODEL_PATH.name == "modelo_taparroscas.keras"


def test_callbacks(tmp_path):
    monitor = train.EpochMonitor(5, verbose=False)
    cbs = train.build_callbacks(tmp_path / "ckpt" / "c.keras", tmp_path / "history.csv", tmp_path / "logs", monitor)
    tipos = [type(c).__name__ for c in cbs]
    assert tipos == ["EpochMonitor", "TerminateOnNaN", "EarlyStopping", "ModelCheckpoint",
                     "ReduceLROnPlateau", "CSVLogger", "TensorBoard"]
    for c in cbs:
        if hasattr(c, "monitor") and isinstance(c.monitor, str):
            assert c.monitor == "val_loss"                 # nunca métricas de test
    early = next(c for c in cbs if isinstance(c, keras.callbacks.EarlyStopping))
    reduce = next(c for c in cbs if isinstance(c, keras.callbacks.ReduceLROnPlateau))
    assert early.patience == 7 and early.restore_best_weights
    assert (reduce.patience, reduce.factor, reduce.min_lr) == (3, 0.5, 1e-6)
    sin_tb = train.build_callbacks(tmp_path / "c.keras", tmp_path / "h.csv")
    assert "TensorBoard" not in [type(c).__name__ for c in sin_tb]


def test_monitor_detiene_ante_nan():
    class FakeOptimizer:
        learning_rate = 0.001

    class FakeModel:
        optimizer, stop_training = FakeOptimizer(), False

    monitor = train.EpochMonitor(3, verbose=False)
    monitor.set_model(FakeModel())
    monitor.on_epoch_begin(0)
    logs = {"loss": float("nan"), "val_loss": 0.5}
    monitor.on_epoch_end(0, logs)
    assert monitor.nan_detected and monitor.model.stop_training
    assert logs["learning_rate"] == pytest.approx(0.001) and "epoch_time_s" in logs


def test_mejor_epoca():
    assert train.best_epoch({"val_loss": [0.7, 0.5, 0.6]}) == (2, 0.5)
    assert train.best_epoch({"val_loss": [float("nan")]}) == (None, None)
    assert train.best_epoch({}) == (None, None)


def test_semillas_reproducibles():
    train.set_seeds(7)
    a = [w.copy() for w in train.cnn.build_model().get_weights()]
    train.set_seeds(7)
    b = train.cnn.build_model().get_weights()
    assert all((x == y).all() for x, y in zip(a, b))


# --- Validación previa ---------------------------------------------------------------

def test_preflight_dataset_real_valido(phase6_dataset):
    info = train.preflight(phase6_dataset / "splits", phase6_dataset)
    assert set(info["samples"]) == {"train", "validation"}
    stats = info["stats"]
    total_caps = sum(st["caps"][c] for st in stats.values() for c in ("buenas", "malas"))
    assert total_caps == 28                                  # cada tapa en un solo conjunto
    assert "resolutions" in info["quality"] and info["quality"]["resolutions"] == {"320x240": 28}


def test_preflight_sin_metadatos_es_dataset_vacio(tmp_path):
    with pytest.raises(dp.EmptyDatasetError):
        train.preflight(tmp_path / "splits", tmp_path)


def test_preflight_manifiestos_vacios(tmp_path, manifest_writer):
    for name in ("train", "validation", "test"):
        manifest_writer(tmp_path / f"{name}.csv", [])
    with pytest.raises(dp.EmptyDatasetError):
        train.preflight(tmp_path, tmp_path, check_dataset=False)


def test_preflight_clase_ausente(split_env, manifest_writer):
    dataset_dir, splits_dir, rows = split_env
    manifest_writer(splits_dir / "train.csv", [r for r in rows["train"] if r["label"] == "buenas"])
    with pytest.raises(dp.PipelineError, match="no contiene la clase"):
        train.preflight(splits_dir, dataset_dir, check_dataset=False)


def test_preflight_imagen_invalida(split_env):
    dataset_dir, splits_dir, rows = split_env
    (dataset_dir / rows["train"][0]["relative_path"]).write_bytes(b"no es imagen")
    with pytest.raises(dp.PipelineError, match="inválida"):
        train.preflight(splits_dir, dataset_dir, check_dataset=False)


def test_preflight_fuga_entre_conjuntos(split_env, manifest_writer):
    dataset_dir, splits_dir, rows = split_env
    manifest_writer(splits_dir / "test.csv", rows["test"] + [rows["validation"][0]])
    with pytest.raises(dp.PipelineError, match="Fuga"):
        train.preflight(splits_dir, dataset_dir, check_dataset=False)


# --- Entrenamiento real corto ------------------------------------------------------

def test_entrenamiento_completado(trained):
    r = trained["result"]
    assert r["status"] == em.STATUS_COMPLETED and r["error"] is None
    assert 1 <= r["epochs_run"] <= 3 and r["best_epoch"] is not None
    assert math.isfinite(r["best_val_loss"])
    exp = em.Experiment(trained["experiments"] / r["run_id"])
    for path in (exp.config_path, exp.history_csv, exp.history_json, exp.metadata_path,
                 exp.best_model_path, exp.checkpoint_path):
        assert path.is_file(), path
    assert any(exp.logs_dir.rglob("*"))                   # registros de TensorBoard
    assert len(r["plots"]) == 6 and r["plots_skipped"] == {}


def test_registro_del_experimento(trained):
    exp = em.Experiment(trained["experiments"] / trained["result"]["run_id"])
    cfg = exp.load_config()
    for key in ("created", "architecture", "hyperparameters", "versions", "device", "dataset",
                "manifest_sha256", "duration_s", "epochs_run", "best_epoch", "class_weights", "status"):
        assert key in cfg, key
    assert cfg["hyperparameters"]["random_seed"] == 42
    assert cfg["architecture"]["parameters"]["trainable"] == 101_569
    assert set(cfg["manifest_sha256"]) == {"train", "validation", "test"}
    history = json.loads(exp.history_json.read_text(encoding="utf-8"))
    assert {"loss", "val_loss", "val_auc", "learning_rate", "epoch_time_s"} <= set(history)
    meta = json.loads(exp.metadata_path.read_text(encoding="utf-8"))
    assert meta["trained"] is True and meta["validated"] is False
    assert meta["experiment_id"] == exp.run_id


def test_entrenamiento_no_carga_test_ni_lo_modifica(trained):
    split_dir = trained["dataset"] / "splits"
    test_paths = {str(trained["dataset"] / r["relative_path"]) for r in dp.read_manifest(split_dir / "test.csv")}
    assert trained["loaded"] and test_paths.isdisjoint(trained["loaded"])
    assert em.file_sha256(split_dir / "test.csv") == trained["test_hash_before"]


def test_interrupcion_no_se_marca_completada(phase6_dataset, tmp_path, monkeypatch):
    def interrumpir(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(keras.Model, "fit", interrumpir)
    r = train.train_model(epochs=2, batch_size=8, splits_dir=phase6_dataset / "splits", dataset_dir=phase6_dataset,
                          experiments_dir=tmp_path, check_dataset=False, verbose=False)
    assert r["status"] == em.STATUS_INTERRUPTED
    exp = em.Experiment(tmp_path / r["run_id"])
    assert exp.load_config()["status"] == em.STATUS_INTERRUPTED
    assert not exp.best_model_path.exists()
    with pytest.raises(em.ExperimentError):
        em.open_experiment("latest", tmp_path, require_completed=True)


def test_error_se_registra_como_fallido(phase6_dataset, tmp_path, monkeypatch):
    def romper(*args, **kwargs):
        raise MemoryError("sin memoria")
    monkeypatch.setattr(keras.Model, "fit", romper)
    with pytest.raises(train.TrainingError):
        train.train_model(epochs=1, batch_size=8, splits_dir=phase6_dataset / "splits",
                          dataset_dir=phase6_dataset, experiments_dir=tmp_path, check_dataset=False, verbose=False)
    assert em.list_experiments(tmp_path)[0].load_config()["status"] == em.STATUS_FAILED


# --- Línea de comandos y prueba técnica ----------------------------------------------

def test_cli_dataset_vacio(monkeypatch, capsys):
    def vacio(**kwargs):
        raise dp.EmptyDatasetError("sin imágenes")
    monkeypatch.setattr(train, "train_model", vacio)
    assert train.main([]) == 1
    assert "ENTRENAMIENTO REAL PENDIENTE" in capsys.readouterr().out


def test_smoke_test_sintetico(monkeypatch):
    def vacio(*args, **kwargs):
        raise dp.EmptyDatasetError("vacío")
    monkeypatch.setattr(dp, "load_split_samples", vacio)
    antes = sorted(p.name for d in config.CLASS_DIRS.values() for p in d.iterdir())
    model_before = em.file_sha256(config.MODEL_PATH) if config.MODEL_PATH.exists() else None
    result = train.smoke_test()
    assert result["data_source"].startswith("sintetica") and result["metrics_are_valid"] is False
    assert result["backward"]["callbacks_ok"] and result["save_load_ok"]
    assert sorted(p.name for d in config.CLASS_DIRS.values() for p in d.iterdir()) == antes
    model_after = em.file_sha256(config.MODEL_PATH) if config.MODEL_PATH.exists() else None
    assert model_before == model_after
