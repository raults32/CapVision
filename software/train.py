"""Entrenamiento de la CNN (Fase 6).

Uso (desde la raíz, con el entorno virtual activo)::

    python -m software.train                                  # configuración de config.py
    python -m software.train --epochs 50 --batch-size 32 --learning-rate 0.001 --name base
    python -m software.train --smoke-test                     # prueba técnica (datos sintéticos)

Reglas que este módulo garantiza:
- Antes de entrenar se valida el dataset real (imágenes, metadatos, etiquetas,
  división y fuga). Si está vacío o tiene errores críticos, NO se entrena.
- Solo se usan ``train`` (ajuste de pesos) y ``validation`` (callbacks). El
  manifiesto ``test`` se lee únicamente para verificar que no haya fuga y para
  registrar su hash; nunca se cargan sus imágenes aquí.
- El aumento de datos y los pesos de clase se aplican/calculan solo con ``train``.
- Cada corrida queda en ``experiments/<run_id>/`` (ver experiment_manager.py).
- Un entrenamiento interrumpido (Ctrl+C) o con NaN nunca se marca como completado.

MAPA: los pasos del entrenamiento están en ``train_model()`` con títulos "PASO":

    PASO 1. Cargar fotos: 182 de entrenamiento (estudiar) y 41 de validación (repasar)
    PASO 2. Preprocesamiento (CLAHE, recorte, Sobel) y aumento de datos
    PASO 3. Pesos de clase (hay más buenas que malas)
    PASO 4. Construir la CNN
    PASO 5. Armar los lotes de imágenes
    PASO 6. ENTRENAR: model.fit()  (retropropagación + Adam)
    PASO 7. Guardar el mejor modelo

El examen final con las 40 fotos de prueba NO está aquí: está en software/evaluate.py.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from software import config
from software import data_pipeline as dp
from software import experiment_manager as em
from software import model as cnn
from software.augmentation import build_augmentation, describe_augmentation
from software.preprocessing import CapROI


class TrainingError(RuntimeError):
    """El entrenamiento no puede iniciarse o falló numéricamente."""


def set_seeds(seed: int = config.RANDOM_SEED) -> None:
    """Fija las semillas de Python, NumPy y TensorFlow (pesos iniciales y mezcla)."""
    keras.utils.set_random_seed(seed)


def hyperparameters(**overrides) -> dict:
    """Hiperparámetros vigentes (config.py + argumentos de terminal)."""
    hp = {
        "image_size": list(config.IMAGE_SIZE),
        "channels": config.IMAGE_CHANNELS,
        "batch_size": config.BATCH_SIZE,
        "epochs": config.EPOCHS,
        "learning_rate": config.LEARNING_RATE,
        "dropout_rate": config.DROPOUT_RATE,
        "conv_filters": list(config.CONV_FILTERS),
        "dense_units": config.DENSE_UNITS,
        "decision_threshold": config.DECISION_THRESHOLD,
        "aspect_strategy": config.ASPECT_STRATEGY,
        "random_seed": config.RANDOM_SEED,
        "augmentation": config.AUGMENTATION_ENABLED,
        "class_weight": config.USE_CLASS_WEIGHT,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "reduce_lr_patience": config.REDUCE_LR_PATIENCE,
        "reduce_lr_factor": config.REDUCE_LR_FACTOR,
        "min_learning_rate": config.MIN_LEARNING_RATE,
    }
    hp.update({k: v for k, v in overrides.items() if v is not None})
    return hp


# ---------------------------------------------------------------------------
# Validación previa del dataset
# ---------------------------------------------------------------------------

def split_statistics(splits_dir: Path = config.SPLITS_DIR) -> dict:
    """Imágenes y taparrosca físicas por clase en cada manifiesto existente."""
    stats = {}
    for name in ("train", "validation", "test"):
        path = Path(splits_dir) / f"{name}.csv"
        if not path.is_file():
            continue
        try:
            rows = dp.read_manifest(path)
        except dp.EmptyDatasetError:
            rows = []
        images = Counter(r["label"] for r in rows)
        caps = {label: len({r["cap_id"] for r in rows if r["label"] == label}) for label in config.CLASS_MAPPING}
        stats[name] = {
            "images": {label: images.get(label, 0) for label in config.CLASS_MAPPING},
            "caps": caps,
            "total": len(rows),
        }
    return stats


def preflight(
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    metadata_csv: Path | None = None,
    verify: bool = True,
    check_dataset: bool = True,
    check_similar: bool = True,
) -> dict:
    """Valida dataset, división y fuga. Lanza ``PipelineError`` si no se puede entrenar.

    ``check_dataset`` ejecuta el validador de la Fase 4 sobre ``images.csv``
    (corruptas, duplicados, etiquetas contradictorias, resoluciones...). Sus
    ERRORES bloquean el entrenamiento; sus advertencias se registran.
    """
    dataset_dir = Path(dataset_dir)
    metadata_csv = Path(metadata_csv) if metadata_csv else dataset_dir / "metadata" / "images.csv"
    warnings: list[str] = []
    quality: dict = {}

    if check_dataset:
        from software.dataset_manager import DatasetManager
        from software.dataset_validator import validate_dataset
        if not metadata_csv.is_file():
            raise dp.EmptyDatasetError(f"No existen los metadatos {metadata_csv}: el dataset real está vacío o "
                                   "no se registró. Capture o importe imágenes (Fase 4).")
        report = validate_dataset(DatasetManager(dataset_dir), check_similar=check_similar)
        if report.has_errors:
            detalle = "; ".join(f"{i.code}: {i.relative_path or i.message}" for i in report.errors[:5])
            raise dp.PipelineError(f"El validador del dataset encontró {len(report.errors)} error(es) "
                                   f"crítico(s): {detalle}. Ejecute python -m scripts.validate_dataset")
        resolutions = Counter(f"{m.width}x{m.height}" for m in report.metrics)
        quality = {"warnings_by_code": report.counts_by_code(), "resolutions": dict(resolutions)}
        if report.warnings:
            warnings.append(f"{len(report.warnings)} advertencia(s) de calidad: {report.counts_by_code()}")

    samples = dp.load_split_samples(("train", "validation"), splits_dir, dataset_dir)
    if verify:
        for rows in samples.values():
            dp.verify_images(rows)
    stats = split_statistics(splits_dir)
    for name in ("train", "validation"):
        missing = [label for label, n in stats[name]["images"].items() if n == 0]
        if missing:
            raise dp.PipelineError(f"El conjunto {name} no contiene la clase {missing}: la división no es confiable.")
        few = {label: n for label, n in stats[name]["caps"].items() if n < 2}
        if few:
            warnings.append(f"{name} tiene muy pocas taparroscas físicas por clase: {few}")
    if "test" not in stats or stats["test"]["total"] == 0:
        warnings.append("No hay conjunto de prueba: no podrá hacerse la evaluación final independiente.")
    if dp.split_is_stale(splits_dir, metadata_csv):
        warnings.append("images.csv cambió después de la división: regenere los splits.")
    train_counts = stats["train"]["images"]
    ratio = min(train_counts.values()) / max(train_counts.values())
    if ratio < 0.5:
        warnings.append(f"Clases desbalanceadas en train (proporción {ratio:.2f}); se usarán pesos de clase.")
    return {"samples": samples, "stats": stats, "warnings": warnings, "quality": quality,
            "balance_ratio": round(ratio, 3)}


# ---------------------------------------------------------------------------
# Callbacks y monitoreo
# ---------------------------------------------------------------------------

class EpochMonitor(keras.callbacks.Callback):
    """Muestra un resumen legible por época, registra lr y duración, y detiene ante NaN."""

    def __init__(self, epochs: int, verbose: bool = True) -> None:
        super().__init__()
        self.epochs = epochs
        self.verbose = verbose
        self.nan_detected = False
        self._start = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        logs["learning_rate"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        logs["epoch_time_s"] = round(time.perf_counter() - self._start, 2)
        bad = [k for k, v in logs.items() if isinstance(v, (int, float)) and not math.isfinite(v)]
        if bad:
            self.nan_detected = True
            self.model.stop_training = True
            print(f"ERROR numérico en la época {epoch + 1}: valores no finitos en {bad}. Entrenamiento detenido.")
        if self.verbose:
            g = lambda k: logs.get(k, float("nan"))  # noqa: E731
            print(f"Época {epoch + 1}/{self.epochs} | pérdida {g('loss'):.4f} / val {g('val_loss'):.4f} | "
                  f"exactitud {g('accuracy'):.3f} / val {g('val_accuracy'):.3f} | "
                  f"val precision {g('val_precision'):.3f} recall {g('val_recall'):.3f} auc {g('val_auc'):.3f} | "
                  f"lr {logs['learning_rate']:.2e} | {logs['epoch_time_s']:.1f} s")


def build_callbacks(
    checkpoint_path: Path,
    history_csv: Path,
    logs_dir: Path | None = None,
    monitor: EpochMonitor | None = None,
    early_stopping_patience: int = config.EARLY_STOPPING_PATIENCE,
) -> list[keras.callbacks.Callback]:
    """Callbacks del entrenamiento. Todos los que deciden algo monitorean ``val_loss``.

    - EarlyStopping: detiene si val_loss no mejora en ``EARLY_STOPPING_PATIENCE`` épocas y restaura los mejores pesos.
    - ModelCheckpoint: guarda el modelo cada vez que val_loss mejora (nunca usa test).
    - ReduceLROnPlateau: divide la tasa de aprendizaje entre 2 si val_loss se estanca ``REDUCE_LR_PATIENCE`` épocas.
    - CSVLogger: escribe una fila por época (se conserva aunque se interrumpa).
    - TensorBoard: registros locales para ``tensorboard --logdir experiments`` (si ``logs_dir``).
    - TerminateOnNaN: corta en el mismo lote si la pérdida deja de ser finita.
    """
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    callbacks: list[keras.callbacks.Callback] = [monitor] if monitor else []
    callbacks += [
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=early_stopping_patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.REDUCE_LR_FACTOR, patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LEARNING_RATE, verbose=1),
        keras.callbacks.CSVLogger(str(history_csv)),
    ]
    if logs_dir is not None:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=str(logs_dir)))
    return callbacks


class StopRequest(keras.callbacks.Callback):
    """Detiene el entrenamiento de forma ordenada cuando ``should_stop()`` es verdadero.

    Se usa desde la interfaz gráfica (Fase 9): no mata el hilo; Keras termina el
    lote en curso y ``train_model`` registra el experimento como INTERRUMPIDO,
    conservando los checkpoints que ya se guardaron.
    """

    def __init__(self, should_stop) -> None:
        super().__init__()
        self.should_stop = should_stop
        self.requested = False

    def _check(self) -> None:
        if not self.requested and self.should_stop():
            self.requested = True
            self.model.stop_training = True

    def on_train_batch_end(self, batch, logs=None):
        self._check()

    def on_epoch_end(self, epoch, logs=None):
        self._check()


def best_epoch(history: dict) -> tuple[int | None, float | None]:
    """Época (1-based) con menor val_loss finita."""
    values = history.get("val_loss") or []
    finite = [(v, i) for i, v in enumerate(values) if math.isfinite(v)]
    if not finite:
        return None, None
    value, index = min(finite)
    return index + 1, float(value)


# ---------------------------------------------------------------------------
# Entrenamiento real
# ---------------------------------------------------------------------------

def train_model(
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    dropout_rate: float | None = None,
    name: str | None = None,
    augmentation: bool | None = None,
    class_weight: bool | None = None,
    tensorboard: bool = config.USE_TENSORBOARD,
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    experiments_dir: Path = config.EXPERIMENTS_DIR,
    check_dataset: bool = True,
    check_similar: bool = True,
    verbose: bool = True,
    image_size: tuple[int, int] | None = None,
    random_seed: int | None = None,
    early_stopping_patience: int | None = None,
    extra_callbacks: list | None = None,
    should_stop=None,
    gradcam: bool = False,
) -> dict:
    """Entrena la CNN con train/validation y registra todo en un experimento nuevo.

    ``image_size`` construye una arquitectura con esa entrada (la resolución queda
    en los metadatos del experimento). ``extra_callbacks`` recibe el progreso
    (interfaz gráfica) y ``should_stop`` permite solicitar una detención ordenada.
    """
    hp = hyperparameters(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                         dropout_rate=dropout_rate, augmentation=augmentation, class_weight=class_weight,
                         image_size=list(image_size) if image_size else None, random_seed=random_seed,
                         early_stopping_patience=early_stopping_patience)
    if hp["epochs"] <= 0 or hp["batch_size"] <= 0:
        raise TrainingError("epochs y batch_size deben ser positivos.")
    if hp["early_stopping_patience"] < 1:
        raise TrainingError("La paciencia de EarlyStopping debe ser al menos 1.")
    size = (int(hp["image_size"][0]), int(hp["image_size"][1]))
    set_seeds(hp["random_seed"])

    # =============================================================================
    # PASO 1. CARGAR LAS FOTOS
    # train      = 182 fotos -> la red ESTUDIA (ajusta sus pesos con ellas)
    # validation =  41 fotos -> la red REPASA al final de cada época (no aprende de ellas)
    # test       =  40 fotos -> EXAMEN FINAL: no se carga aquí (ver software/evaluate.py)
    # La división 70/15/15 está en config.SPLIT_RATIOS y la hace software/dataset_split.py.
    # =============================================================================
    info = preflight(splits_dir, dataset_dir, check_dataset=check_dataset, check_similar=check_similar)
    train_s, val_s = info["samples"]["train"], info["samples"]["validation"]

    # =============================================================================
    # PASO 2. PREPROCESAMIENTO Y AUMENTO DE DATOS
    # Preprocesamiento (ROI, gris, CLAHE, recorte de la tapa, Sobel) -> software/preprocessing.py
    # Aumento de datos (espejo, desplazamiento, zoom, brillo, contraste), SOLO para train
    # -> software/augmentation.py
    # =============================================================================
    preprocessing = CapROI.from_env()
    aug_block = build_augmentation(seed=hp["random_seed"], normalized_input=True) if hp["augmentation"] else None
    # =============================================================================
    # PASO 3. PESOS DE CLASE
    # Hay más fotos buenas que malas: los errores en malas pesan más para compensar.
    # =============================================================================
    counts = dp.class_counts(train_s)
    imbalanced = len(set(counts.values())) > 1
    weights = dp.compute_class_weights(train_s) if hp["class_weight"] and imbalanced else None
    # =============================================================================
    # PASO 4. CONSTRUIR LA CNN (Conv + MaxPool x3, Dense, sigmoide) -> software/model.py
    # =============================================================================
    model = cnn.build_model((*size, config.IMAGE_CHANNELS), dropout_rate=hp["dropout_rate"], normalized_input=True)
    cnn.compile_model(model, learning_rate=hp["learning_rate"])

    exp = em.create_experiment(name, experiments_dir, extra={
        "architecture": {"version": config.MODEL_ARCHITECTURE_VERSION, "name": config.MODEL_NAME,
                         "parameters": cnn.count_params(model),
                         "layers": [type(l).__name__ for l in model.layers]},
        "hyperparameters": hp,
        "preprocessing": cnn.build_metadata(model, [], preprocessing=preprocessing)["preprocessing"],
        "augmentation_layers": describe_augmentation(aug_block) if aug_block is not None else [],
        "class_weights": {str(k): round(v, 4) for k, v in weights.items()} if weights else None,
        "dataset": info["stats"],
        "dataset_quality": info["quality"],
        "dataset_warnings": info["warnings"],
        "manifest_sha256": em.manifest_hashes(splits_dir),
        "versions": em.environment_versions(),
        "device": em.device_info(),
        "test_evaluations": [],
    })
    if verbose:
        print(f"Experimento: {exp.path}")
        print(f"train: {info['stats']['train']}   validation: {info['stats']['validation']}")
        for w in info["warnings"]:
            print(f"AVISO: {w}")

    # =============================================================================
    # PASO 5. ARMAR LOS LOTES DE IMÁGENES (software/data_pipeline.py: make_dataset)
    # train_ds: 182 fotos, mezcladas y con aumento de datos.
    # val_ds:    41 fotos, sin aumento (siempre iguales para comparar entre épocas).
    # =============================================================================
    train_ds = dp.make_dataset(train_s, hp["batch_size"], training=True, augmentation=aug_block,
                               image_size=size, seed=hp["random_seed"], preprocessing=preprocessing)
    val_ds = dp.make_dataset(val_s, hp["batch_size"], training=False, image_size=size, preprocessing=preprocessing)
    monitor = EpochMonitor(hp["epochs"], verbose)
    callbacks = build_callbacks(exp.checkpoint_path, exp.history_csv,
                                exp.logs_dir if tensorboard else None, monitor,
                                early_stopping_patience=hp["early_stopping_patience"])
    stopper = StopRequest(should_stop) if should_stop is not None else None
    callbacks += ([stopper] if stopper else []) + list(extra_callbacks or [])

    exp.update(status=em.STATUS_RUNNING)
    start = time.perf_counter()
    status, error, crashed = em.STATUS_COMPLETED, None, False
    # =============================================================================
    # PASO 6. ENTRENAR (model.fit) -> aquí CORRE EL ALGORITMO (retropropagación + Adam)
    # En cada época: la red ve las 182 fotos de train, se equivoca y ajusta sus pesos
    # (retropropagación + Adam). Al final de la época repasa con las 41 de validation.
    # EarlyStopping se detiene si validation deja de mejorar (ver build_callbacks).
    # =============================================================================
    try:
        model.fit(train_ds, validation_data=val_ds, epochs=hp["epochs"], class_weight=weights,
                  callbacks=callbacks, shuffle=False, verbose=0)
    except KeyboardInterrupt:
        status = em.STATUS_INTERRUPTED
        print("\nEntrenamiento interrumpido por el usuario. Se conservan los checkpoints válidos.")
    except Exception as exc:                                   # se registra y se propaga
        status, error, crashed = em.STATUS_FAILED, f"{type(exc).__name__}: {exc}", True
    duration = round(time.perf_counter() - start, 1)
    if stopper is not None and stopper.requested and status == em.STATUS_COMPLETED:
        status = em.STATUS_INTERRUPTED
        if verbose:
            print("Entrenamiento detenido a petición del usuario. Se conservan los checkpoints válidos.")

    keras_history = getattr(model, "history", None)       # no existe si se interrumpe antes de la 1.ª época
    history = {k: [float(v) for v in vals] for k, vals in (keras_history.history if keras_history else {}).items()}
    epochs_run = len(history.get("loss", []))
    if monitor.nan_detected or any(not math.isfinite(v) for v in history.get("loss", [])):
        status, error = em.STATUS_FAILED, "valores NaN/infinitos durante el entrenamiento"
    if status == em.STATUS_COMPLETED and not exp.checkpoint_path.is_file():
        status, error = em.STATUS_FAILED, "no se generó ningún checkpoint válido"
    exp.write_json("history.json", history)
    b_epoch, b_loss = best_epoch(history)

    result = {"run_id": exp.run_id, "path": str(exp.path), "status": status, "error": error,
              "epochs_run": epochs_run, "max_epochs": hp["epochs"], "best_epoch": b_epoch,
              "best_val_loss": b_loss, "duration_s": duration}
    # =============================================================================
    # PASO 7. GUARDAR EL MEJOR MODELO -> experiments/<run_id>/best_model.keras
    # =============================================================================
    if status == em.STATUS_COMPLETED:
        shutil.copy2(exp.checkpoint_path, exp.best_model_path)
        best = cnn.load_model(exp.best_model_path)
        x_val, y_val = next(iter(val_ds))
        cnn.check_prediction(best, x_val)                      # carga y salida válidas
        meta = cnn.build_metadata(best, [cnn.STATE_BUILT, cnn.STATE_COMPILED, cnn.STATE_TRAINED],
                                  model_file=exp.best_model_path.name, preprocessing=preprocessing,
                                  extra={"experiment_id": exp.run_id, "training_date": exp.load_config()["created"],
                                         "images_used": {k: v["images"] for k, v in info["stats"].items()},
                                         "evaluation_status": "pendiente"})
        cnn.write_metadata(meta, exp.metadata_path)
        result["model_path"] = str(exp.best_model_path)
        if gradcam:
            from software.gradcam import save_validation_gradcam
            result["gradcam_path"] = str(save_validation_gradcam(best, x_val, y_val, exp.plots_dir / "gradcam.png"))

    from software.training_visualizer import diagnose_learning, plot_history
    plots = plot_history(history, exp.plots_dir, exp.run_id, b_epoch)
    result["plots"] = [str(p) for p in plots["created"]]
    result["plots_skipped"] = plots["skipped"]
    diagnosis = diagnose_learning(history)
    exp.write_json("diagnosis.json", diagnosis)
    result["diagnosis"] = diagnosis
    exp.update(status=status, error=error, duration_s=duration, epochs_run=epochs_run, best_epoch=b_epoch,
               best_val_loss=b_loss, stopped_early=epochs_run < hp["epochs"] and status == em.STATUS_COMPLETED,
               model_file=exp.best_model_path.name if status == em.STATUS_COMPLETED else None)
    if crashed:
        raise TrainingError(f"El entrenamiento falló ({exp.run_id}): {error}")
    return result


# ---------------------------------------------------------------------------
# Prueba técnica (smoke test, Fase 5)
# ---------------------------------------------------------------------------

def synthetic_dataset(n: int = 8, batch_size: int = 4, seed: int = config.RANDOM_SEED,
                      training: bool = False, augmentation=None, normalized_input: bool = False) -> tf.data.Dataset:
    """Tensores aleatorios en memoria (forma de entrada real). NUNCA se escriben a disco."""
    rng = np.random.default_rng(seed)
    h, w = config.IMAGE_SIZE
    images = rng.integers(0, 256, size=(n, h, w, 3)).astype(np.float32)
    if normalized_input:
        images = np.repeat(images[..., :1], 3, axis=-1) / np.float32(255)
    labels = np.array([[i % 2] for i in range(n)], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(n, seed=seed)
    ds = ds.batch(batch_size)
    if augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y))
    return ds.prefetch(tf.data.AUTOTUNE)


def _real_datasets(max_images: int, batch_size: int, augmentation, preprocessing: CapROI):
    """Toma unas pocas imágenes reales si hay división válida; ``None`` si el dataset está vacío."""
    try:
        samples = dp.load_split_samples(("train", "validation"))
    except dp.EmptyDatasetError:
        return None
    except dp.PipelineError as exc:
        if "No existe el manifiesto" in str(exc):
            return None
        raise
    train_s, val_s = samples["train"][:max_images], samples["validation"][:max_images]
    return (dp.make_dataset(train_s, batch_size, training=True, augmentation=augmentation,
                            preprocessing=preprocessing),
            dp.make_dataset(val_s, batch_size, training=False, preprocessing=preprocessing))


def smoke_test(max_images: int = 8, batch_size: int = 4, write_metadata: bool = False) -> dict:
    """Comprueba forward, backward, callbacks y guardado con pocos lotes (no son métricas)."""
    set_seeds()
    result: dict = {"kind": "prueba_tecnica", "metrics_are_valid": False}
    preprocessing = CapROI.from_env()
    augmentation = build_augmentation(normalized_input=True) if config.AUGMENTATION_ENABLED else None
    data = _real_datasets(max_images, batch_size, augmentation, preprocessing)
    if data is None:
        result["data_source"] = "sintetica (dataset real vacío)"
        train_ds = synthetic_dataset(8, batch_size, training=True, augmentation=augmentation, normalized_input=True)
        val_ds = synthetic_dataset(4, batch_size, seed=config.RANDOM_SEED + 1, normalized_input=True)
    else:
        result["data_source"] = f"real (máx. {max_images} imágenes por conjunto)"
        train_ds, val_ds = data
    result["augmentation"] = describe_augmentation(augmentation) if augmentation is not None else []

    model = cnn.create_model(normalized_input=True)
    result["parameters"] = cnn.count_params(model)
    x_val, _ = next(iter(val_ds))
    result["forward"] = cnn.check_prediction(model, x_val)

    before = [w.copy() for w in model.get_weights()]
    with tempfile.TemporaryDirectory(prefix="smoke_") as tmp:
        tmp = Path(tmp)
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=1, steps_per_epoch=2, validation_steps=1,
            callbacks=build_callbacks(tmp / "ckpt" / "best.keras", tmp / "history.csv", tmp / "logs"),
            shuffle=False, verbose=0,
        )
        after = model.get_weights()
        changed = sum(not np.array_equal(a, b) for a, b in zip(before, after))
        losses = [float(v) for v in history.history["loss"]]
        if not all(np.isfinite(losses)):
            raise TrainingError("La pérdida de entrenamiento no es finita.")
        if changed == 0:
            raise TrainingError("Ningún peso cambió: la retropropagación no está funcionando.")
        result["backward"] = {
            "weight_tensors_changed": changed, "weight_tensors_total": len(after),
            "loss": losses, "val_loss": [float(v) for v in history.history["val_loss"]],
            "callbacks_ok": (tmp / "history.csv").is_file() and (tmp / "ckpt" / "best.keras").is_file()
            and any((tmp / "logs").rglob("*")),
        }
        test_path = cnn.save_model(model, tmp / "untrained_test.keras", trained=False)
        reloaded = cnn.load_model(test_path)
        same = np.allclose(model.predict(x_val, verbose=0), reloaded.predict(x_val, verbose=0), atol=1e-6)
        result["save_load_ok"] = bool(same)

    if write_metadata:
        meta = cnn.build_metadata(
            model, [cnn.STATE_BUILT, cnn.STATE_COMPILED, cnn.STATE_TECH_TESTED], model_file=None,
            preprocessing=preprocessing,
            extra={"augmentation": result["augmentation"], "notes": "Modelo no entrenado: no existe archivo de pesos."},
        )
        result["metadata_path"] = str(cnn.write_metadata(meta).relative_to(config.PROJECT_ROOT))
    return result


def print_smoke(result: dict) -> None:
    print("=" * 64)
    print("PRUEBA TÉCNICA DE ENTRENAMIENTO (no son métricas del modelo)")
    print("=" * 64)
    print(f"Datos: {result['data_source']}")
    print(f"Aumento (solo entrenamiento): {', '.join(result['augmentation']) or 'desactivado'}")
    p = result["parameters"]
    print(f"Parámetros: {p['total']:,} (entrenables {p['trainable']:,}, no entrenables {p['non_trainable']:,})")
    fw = result["forward"]
    print(f"Forward: {len(fw['probabilities'])} salidas finitas en [0, 1]")
    bw = result["backward"]
    print(f"Backward: {bw['weight_tensors_changed']}/{bw['weight_tensors_total']} tensores de pesos cambiaron; "
          f"pérdida finita; callbacks {'OK' if bw['callbacks_ok'] else 'FALLARON'}")
    print(f"Guardar/cargar modelo de prueba (.keras temporal): {'OK' if result['save_load_ok'] else 'FALLÓ'}")
    print("AVISO: el modelo NO está entrenado; sus predicciones no clasifican taparroscas.")


def print_result(result: dict) -> None:
    print("=" * 64)
    print(f"Experimento {result['run_id']}: {result['status'].upper()}")
    print(f"Épocas ejecutadas: {result['epochs_run']}/{result['max_epochs']}   Duración: {result['duration_s']} s")
    if result["best_epoch"]:
        print(f"Mejor época: {result['best_epoch']} (val_loss {result['best_val_loss']:.4f})")
    if result.get("model_path"):
        print(f"Mejor modelo: {result['model_path']}")
    if result.get("gradcam_path"):
        print(f"Grad-CAM de validación: {result['gradcam_path']}")
    for item in result["diagnosis"]["findings"]:
        print(f"- {item}")
    if result["status"] == em.STATUS_COMPLETED:
        print("Siguiente paso: python -m software.evaluate --split validation   y   "
              "python -m scripts.optimize_threshold")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento de la CNN de taparroscas.")
    parser.add_argument("--epochs", type=int, help=f"máximo de épocas (config: {config.EPOCHS})")
    parser.add_argument("--batch-size", type=int, help=f"tamaño de lote (config: {config.BATCH_SIZE})")
    parser.add_argument("--learning-rate", type=float, help=f"tasa de aprendizaje (config: {config.LEARNING_RATE})")
    parser.add_argument("--dropout", type=float, help=f"dropout (config: {config.DROPOUT_RATE})")
    parser.add_argument("--name", help="nombre del experimento (se añade al identificador)")
    parser.add_argument("--no-augmentation", action="store_true", help="desactivar el aumento de datos")
    parser.add_argument("--no-class-weight", action="store_true", help="no usar pesos de clase")
    parser.add_argument("--no-tensorboard", action="store_true", help="no escribir registros de TensorBoard")
    parser.add_argument("--no-similar", action="store_true", help="omitir la búsqueda de casi duplicados (lenta)")
    parser.add_argument("--gradcam", action="store_true", help="guardar Grad-CAM de un lote de validación")
    parser.add_argument("--smoke-test", action="store_true", help="prueba técnica con datos sintéticos")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        try:
            result = smoke_test()
        except (dp.PipelineError, TrainingError, cnn.PredictionCheckError) as exc:
            print(f"ERROR: {exc}")
            return 1
        print_smoke(result)
        return 0 if result["save_load_ok"] and result["backward"]["callbacks_ok"] else 1
    try:
        result = train_model(
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            dropout_rate=args.dropout, name=args.name,
            augmentation=False if args.no_augmentation else None,
            class_weight=False if args.no_class_weight else None,
            tensorboard=config.USE_TENSORBOARD and not args.no_tensorboard,
            check_similar=not args.no_similar,
            gradcam=args.gradcam,
        )
    except dp.EmptyDatasetError as exc:
        print(f"ENTRENAMIENTO REAL PENDIENTE: {exc}")
        return 1
    except dp.PipelineError as exc:
        print(f"NO SE ENTRENÓ: {exc}")
        return 1
    except (TrainingError, em.ExperimentError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print_result(result)
    return 0 if result["status"] == em.STATUS_COMPLETED else 1


if __name__ == "__main__":
    sys.exit(main())
