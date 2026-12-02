"""Pruebas de software/experiment_manager.py."""

from datetime import datetime

import pytest

from software import experiment_manager as em

NOW = datetime(2026, 12, 1, 23, 0, 0)


def test_estructura_del_experimento(tmp_path):
    exp = em.create_experiment("Base LR 0.001", tmp_path, now=NOW)
    assert exp.run_id == "run_20261201_230000_base_lr_0_001"
    for sub in ("checkpoints", "logs", "plots", "evaluation"):
        assert (exp.path / sub).is_dir()
    cfg = exp.load_config()
    assert cfg["status"] == em.STATUS_CREATED and cfg["created"] == "2026-12-01T23:00:00"


def test_no_sobrescribe_experimentos(tmp_path):
    a = em.create_experiment(None, tmp_path, now=NOW)
    b = em.create_experiment(None, tmp_path, now=NOW)
    c = em.create_experiment(None, tmp_path, now=NOW)
    assert [a.run_id, b.run_id, c.run_id] == ["run_20261201_230000", "run_20261201_230000_2", "run_20261201_230000_3"]


def test_actualizar_estado(tmp_path):
    exp = em.create_experiment(None, tmp_path, now=NOW)
    exp.update(status=em.STATUS_COMPLETED, epochs_run=5)
    assert exp.load_config()["epochs_run"] == 5
    with pytest.raises(em.ExperimentError):
        exp.update(status="terminado_mas_o_menos")


def test_abrir_ultimo_y_completado(tmp_path):
    first = em.create_experiment("a", tmp_path, now=NOW)
    first.update(status=em.STATUS_COMPLETED)
    second = em.create_experiment("b", tmp_path, now=datetime(2026, 12, 2, 1, 0, 0))
    second.update(status=em.STATUS_INTERRUPTED)
    assert em.open_experiment("latest", tmp_path).run_id == second.run_id
    assert em.open_experiment("latest", tmp_path, require_completed=True).run_id == first.run_id
    with pytest.raises(em.ExperimentError, match="no terminó"):
        em.open_experiment(second.run_id, tmp_path, require_completed=True)
    with pytest.raises(em.ExperimentError):
        em.open_experiment("run_inexistente", tmp_path)


def test_sin_experimentos(tmp_path):
    assert em.list_experiments(tmp_path / "nada") == []
    assert em.compare_experiments(tmp_path) == []
    with pytest.raises(em.ExperimentError):
        em.open_experiment("latest", tmp_path)


def test_comparacion_solo_valores_registrados(tmp_path):
    exp = em.create_experiment("x", tmp_path, now=NOW, extra={"hyperparameters": {"learning_rate": 0.001}})
    exp.update(status=em.STATUS_COMPLETED, best_val_loss=0.4)
    row = em.compare_experiments(tmp_path)[0]
    assert row["best_val_loss"] == 0.4 and row["learning_rate"] == 0.001
    assert row["val_auc"] is None and row["selected_threshold"] is None and row["test_evaluated"] is False


def test_hash_de_manifiestos(tmp_path):
    (tmp_path / "train.csv").write_text("a\n", encoding="utf-8")
    hashes = em.manifest_hashes(tmp_path)
    assert hashes["train"] and hashes["validation"] is None and hashes["test"] is None


def test_versiones_y_dispositivo():
    versions = em.environment_versions()
    assert {"python", "tensorflow", "keras", "numpy", "opencv", "scikit_learn"} <= set(versions)
    assert em.device_info()["device"] in ("CPU", "GPU")
