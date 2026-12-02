"""Administración de experimentos de entrenamiento.

Cada corrida vive en su propia carpeta (nunca se sobrescribe otra)::

    experiments/
    └── run_20261201_230000[_nombre]/
        ├── config.json          # fecha, arquitectura, hiperparámetros, datos, versiones, estado
        ├── history.csv          # una fila por época (CSVLogger)
        ├── history.json
        ├── metadata.json        # metadatos del modelo de esta corrida
        ├── best_model.keras     # mejores pesos según val_loss
        ├── checkpoints/         # checkpoint escrito durante el entrenamiento
        ├── logs/                # registros de TensorBoard
        ├── plots/               # curvas de aprendizaje
        └── evaluation/          # métricas, umbral, matrices, errores

Estados de una corrida: ``creado`` -> ``en_curso`` -> ``completado`` |
``interrumpido`` (Ctrl+C) | ``fallido`` (error o NaN). Solo ``completado``
indica un entrenamiento terminado correctamente.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from software import config

STATUS_CREATED = "creado"
STATUS_RUNNING = "en_curso"
STATUS_COMPLETED = "completado"
STATUS_INTERRUPTED = "interrumpido"
STATUS_FAILED = "fallido"
STATUSES = (STATUS_CREATED, STATUS_RUNNING, STATUS_COMPLETED, STATUS_INTERRUPTED, STATUS_FAILED)

SUBDIRS = ("checkpoints", "logs", "plots", "evaluation")


class ExperimentError(RuntimeError):
    """Error al crear, abrir o actualizar un experimento."""


def slugify(name: str) -> str:
    """Nombre seguro para carpetas: minúsculas, dígitos, guiones bajos."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug[:40]


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


@dataclass
class Experiment:
    """Carpeta de una corrida y acceso a sus archivos."""

    path: Path

    @property
    def run_id(self) -> str:
        return self.path.name

    config_path = property(lambda self: self.path / "config.json")
    history_csv = property(lambda self: self.path / "history.csv")
    history_json = property(lambda self: self.path / "history.json")
    metadata_path = property(lambda self: self.path / "metadata.json")
    best_model_path = property(lambda self: self.path / "best_model.keras")
    checkpoint_path = property(lambda self: self.path / "checkpoints" / "checkpoint.keras")
    logs_dir = property(lambda self: self.path / "logs")
    plots_dir = property(lambda self: self.path / "plots")
    evaluation_dir = property(lambda self: self.path / "evaluation")
    threshold_path = property(lambda self: self.path / "evaluation" / "threshold.json")

    def load_config(self) -> dict:
        if not self.config_path.is_file():
            raise ExperimentError(f"El experimento {self.run_id} no tiene config.json.")
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def update(self, **fields) -> dict:
        """Actualiza campos de ``config.json`` de forma atómica."""
        data = self.load_config()
        if "status" in fields and fields["status"] not in STATUSES:
            raise ExperimentError(f"Estado desconocido: {fields['status']}")
        data.update(fields)
        data["updated"] = datetime.now().isoformat(timespec="seconds")
        _write_json_atomic(self.config_path, data)
        return data

    def write_json(self, relative: str, data: dict) -> Path:
        path = self.path / relative
        _write_json_atomic(path, data)
        return path

    def read_json(self, relative: str) -> dict | None:
        path = self.path / relative
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def create_experiment(name: str | None = None, base_dir: Path = config.EXPERIMENTS_DIR,
                      now: datetime | None = None, extra: dict | None = None) -> Experiment:
    """Crea una carpeta nueva ``run_<fecha>_<hora>[_nombre]`` sin sobrescribir ninguna."""
    now = now or datetime.now()
    base = f"run_{now.strftime('%Y%m%d_%H%M%S')}"
    if name:
        slug = slugify(name)
        if slug:
            base += f"_{slug}"
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    candidate, n = base_dir / base, 2
    while True:
        try:
            candidate.mkdir()          # atómico: falla si ya existe
            break
        except FileExistsError:
            candidate, n = base_dir / f"{base}_{n}", n + 1
    exp = Experiment(candidate)
    for sub in SUBDIRS:
        (candidate / sub).mkdir()
    data = {
        "run_id": exp.run_id,
        "name": name or "",
        "created": now.isoformat(timespec="seconds"),
        "status": STATUS_CREATED,
    }
    if extra:
        data.update(extra)
    _write_json_atomic(exp.config_path, data)
    return exp


def list_experiments(base_dir: Path = config.EXPERIMENTS_DIR) -> list[Experiment]:
    """Experimentos con ``config.json``, del más antiguo al más reciente."""
    base_dir = Path(base_dir)
    if not base_dir.is_dir():
        return []
    return sorted((Experiment(p) for p in base_dir.iterdir() if (p / "config.json").is_file()),
                  key=lambda e: e.run_id)


def open_experiment(run: str = "latest", base_dir: Path = config.EXPERIMENTS_DIR,
                    require_completed: bool = False) -> Experiment:
    """Abre una corrida por nombre o la más reciente (``latest``; con ``require_completed`` la última completada)."""
    runs = list_experiments(base_dir)
    if run == "latest":
        if require_completed:
            runs = [e for e in runs if e.load_config().get("status") == STATUS_COMPLETED]
        if not runs:
            raise ExperimentError("No hay experimentos" + (" completados" if require_completed else "") +
                                  f" en {base_dir}. Entrene primero: python -m software.train")
        return runs[-1]
    exp = Experiment(Path(base_dir) / run)
    if not exp.config_path.is_file():
        raise ExperimentError(f"No existe el experimento '{run}' en {base_dir}.")
    if require_completed and exp.load_config().get("status") != STATUS_COMPLETED:
        raise ExperimentError(f"El experimento '{run}' no terminó correctamente "
                              f"(estado: {exp.load_config().get('status')}).")
    return exp


def compare_experiments(base_dir: Path = config.EXPERIMENTS_DIR) -> list[dict]:
    """Tabla resumida para comparar corridas (solo valores registrados, nada estimado)."""
    rows = []
    for exp in list_experiments(base_dir):
        cfg = exp.load_config()
        hp = cfg.get("hyperparameters", {})
        val = (exp.read_json("evaluation/metrics_validation.json") or {}).get("metrics", {})
        thr = exp.read_json("evaluation/threshold.json") or {}
        rows.append({
            "run_id": exp.run_id,
            "status": cfg.get("status"),
            "epochs_run": cfg.get("epochs_run"),
            "best_epoch": cfg.get("best_epoch"),
            "best_val_loss": cfg.get("best_val_loss"),
            "learning_rate": hp.get("learning_rate"),
            "dropout_rate": hp.get("dropout_rate"),
            "batch_size": hp.get("batch_size"),
            "val_auc": val.get("roc_auc"),
            "val_defect_approval_rate": val.get("defect_approval_rate"),
            "selected_threshold": thr.get("selected_threshold"),
            "test_evaluated": bool(cfg.get("test_evaluations")),
            "duration_s": cfg.get("duration_s"),
        })
    return rows


# ---------------------------------------------------------------------------
# Datos de entorno y de los manifiestos
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def manifest_hashes(splits_dir: Path = config.SPLITS_DIR) -> dict[str, str | None]:
    """Hash de cada manifiesto: permite detectar si train/validation/test cambiaron."""
    return {name: file_sha256(Path(splits_dir) / f"{name}.csv") for name in ("train", "validation", "test")}


def environment_versions() -> dict[str, str]:
    import cv2
    import keras
    import numpy
    import sklearn
    import tensorflow as tf
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "scikit_learn": sklearn.__version__,
        "os": f"{platform.system()} {platform.release()}",
    }


def device_info() -> dict:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    return {
        "device": "GPU" if gpus else "CPU",
        "gpus": [g.name for g in gpus],
        "processor": platform.processor() or platform.machine(),
    }
