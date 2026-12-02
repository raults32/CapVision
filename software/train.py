"""Entrenamiento de la CNN.

Estado (Fase 5): la infraestructura está lista y probada, pero el
ENTRENAMIENTO COMPLETO está reservado para la Fase 6. Por eso la línea de
comandos solo acepta la prueba técnica:

    python -m software.train --smoke-test

La prueba técnica verifica que la propagación hacia adelante, la
retropropagación, los callbacks y el guardado/carga funcionan. Usa muy pocos
lotes; sus números NO son métricas del modelo. Si el dataset real está vacío,
usa tensores sintéticos en memoria (nunca se guardan en las carpetas del dataset).

Reglas que ``train_model`` respeta (y que la Fase 6 debe conservar):
- Solo se usan ``train`` y ``validation``. ``test`` se lee únicamente para
  verificar que no haya fuga; nunca se usa para callbacks ni para ajustar nada.
- El aumento de datos solo se aplica a ``train``.
- Un modelo sin entrenar nunca se guarda como ``config.MODEL_PATH``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from software import config
from software import data_pipeline as dp
from software import model as cnn
from software.augmentation import build_augmentation, describe_augmentation


def set_seeds(seed: int = config.RANDOM_SEED) -> None:
    """Fija las semillas de Python, NumPy y TensorFlow (pesos iniciales y mezcla)."""
    keras.utils.set_random_seed(seed)


def make_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def hyperparameters() -> dict:
    """Hiperparámetros vigentes (se registran con cada experimento)."""
    return {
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
    }


def build_callbacks(
    run_dir: Path,
    checkpoint_path: Path,
    use_tensorboard: bool = config.USE_TENSORBOARD,
) -> list[keras.callbacks.Callback]:
    """Callbacks que monitorean SOLO la validación (``val_*``), nunca prueba."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path), monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE, min_lr=config.MIN_LEARNING_RATE),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]
    if use_tensorboard and importlib.util.find_spec("tensorboard") is not None:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=str(run_dir / "tensorboard")))
    return callbacks


def preflight(
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    metadata_csv: Path = config.METADATA_CSV,
    verify: bool = True,
) -> dict:
    """Valida manifiestos, archivos, fuga e imágenes antes de entrenar."""
    samples = dp.load_split_samples(("train", "validation"), splits_dir, dataset_dir)
    if verify:
        for rows in samples.values():
            dp.verify_images(rows)
    warnings = []
    if dp.split_is_stale(splits_dir, metadata_csv):
        warnings.append("images.csv cambió después de la división: regenere los splits.")
    for name, rows in samples.items():
        counts = dp.class_counts(rows)
        if any(v == 0 for v in counts.values()):
            warnings.append(f"{name} no contiene ambas clases: {counts}")
    return {"samples": samples, "warnings": warnings}


def train_model(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    run_id: str | None = None,
) -> dict:
    """Entrenamiento completo con train/validation (BASE PARA LA FASE 6; no se ejecuta en la Fase 5).

    Guarda el mejor checkpoint en ``models/experiments/<run_id>/best.keras`` y el
    registro del experimento en ``reports/training/<run_id>/``.
    """
    set_seeds()
    info = preflight(splits_dir, dataset_dir)
    train_s, val_s = info["samples"]["train"], info["samples"]["validation"]
    augmentation = build_augmentation() if config.AUGMENTATION_ENABLED else None
    train_ds = dp.make_dataset(train_s, batch_size, training=True, augmentation=augmentation)
    val_ds = dp.make_dataset(val_s, batch_size, training=False)

    run_id = run_id or make_run_id()
    run_dir = config.TRAINING_REPORTS_DIR / run_id
    checkpoint = config.EXPERIMENTS_DIR / run_id / "best.keras"
    model = cnn.create_model()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        class_weight=dp.compute_class_weights(train_s),
        callbacks=build_callbacks(run_dir, checkpoint), shuffle=False, verbose=2,   # la mezcla la hace tf.data
    )
    record = {
        "run_id": run_id,
        "hyperparameters": hyperparameters(),
        "train_counts": dp.class_counts(train_s),
        "validation_counts": dp.class_counts(val_s),
        "warnings": info["warnings"],
        "epochs_run": len(history.history.get("loss", [])),
        "checkpoint": str(checkpoint.relative_to(config.PROJECT_ROOT)),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    (run_dir / "experiment.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


# ---------------------------------------------------------------------------
# Prueba técnica (smoke test)
# ---------------------------------------------------------------------------

def synthetic_dataset(n: int = 8, batch_size: int = 4, seed: int = config.RANDOM_SEED,
                      training: bool = False, augmentation=None) -> tf.data.Dataset:
    """Tensores aleatorios en memoria (forma de entrada real). NUNCA se escriben a disco."""
    rng = np.random.default_rng(seed)
    h, w = config.IMAGE_SIZE
    images = rng.integers(0, 256, size=(n, h, w, 3)).astype(np.float32)
    labels = np.array([[i % 2] for i in range(n)], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(n, seed=seed)
    ds = ds.batch(batch_size)
    if augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y))
    return ds.prefetch(tf.data.AUTOTUNE)


def _real_datasets(max_images: int, batch_size: int, augmentation):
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
    return (dp.make_dataset(train_s, batch_size, training=True, augmentation=augmentation),
            dp.make_dataset(val_s, batch_size, training=False))


def smoke_test(max_images: int = 8, batch_size: int = 4, write_metadata: bool = True) -> dict:
    """Comprueba forward, backward, callbacks y guardado con pocos lotes."""
    set_seeds()
    result: dict = {"kind": "prueba_tecnica", "metrics_are_valid": False}
    augmentation = build_augmentation() if config.AUGMENTATION_ENABLED else None
    data = _real_datasets(max_images, batch_size, augmentation)
    if data is None:
        result["data_source"] = "sintetica (dataset real vacío)"
        train_ds = synthetic_dataset(8, batch_size, training=True, augmentation=augmentation)
        val_ds = synthetic_dataset(4, batch_size, seed=config.RANDOM_SEED + 1)
    else:
        result["data_source"] = f"real (máx. {max_images} imágenes por conjunto)"
        train_ds, val_ds = data
    result["augmentation"] = describe_augmentation(augmentation) if augmentation is not None else []

    model = cnn.create_model()
    result["parameters"] = cnn.count_params(model)

    # 1) Propagación hacia adelante + verificación de la salida sigmoide.
    x_val, _ = next(iter(val_ds))
    result["forward"] = cnn.check_prediction(model, x_val)

    # 2) Retropropagación: unos pasos de entrenamiento deben cambiar los pesos.
    before = [w.copy() for w in model.get_weights()]
    with tempfile.TemporaryDirectory(prefix="smoke_") as tmp:
        tmp = Path(tmp)
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=1, steps_per_epoch=2, validation_steps=1,
            callbacks=build_callbacks(tmp / "run", tmp / "ckpt" / "best.keras", use_tensorboard=False),
            shuffle=False, verbose=0,
        )
        after = model.get_weights()
        changed = sum(not np.array_equal(a, b) for a, b in zip(before, after))
        losses = [float(v) for v in history.history["loss"]]
        if not all(np.isfinite(losses)):
            raise RuntimeError("La pérdida de entrenamiento no es finita.")
        if changed == 0:
            raise RuntimeError("Ningún peso cambió: la retropropagación no está funcionando.")
        result["backward"] = {
            "weight_tensors_changed": changed, "weight_tensors_total": len(after),
            "loss": losses, "val_loss": [float(v) for v in history.history["val_loss"]],
            "callbacks_ok": (tmp / "run" / "history.csv").is_file() and (tmp / "ckpt" / "best.keras").is_file(),
        }

        # 3) Guardado y carga de un modelo DE PRUEBA (nombre temporal, nunca el final).
        test_path = cnn.save_model(model, tmp / "untrained_test.keras", trained=False)
        reloaded = cnn.load_model(test_path)
        same = np.allclose(model.predict(x_val, verbose=0), reloaded.predict(x_val, verbose=0), atol=1e-6)
        result["save_load_ok"] = bool(same)

    if write_metadata:
        meta = cnn.build_metadata(
            model, [cnn.STATE_BUILT, cnn.STATE_COMPILED, cnn.STATE_TECH_TESTED], model_file=None,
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
    print(f"Forward: {len(fw['probabilities'])} salidas finitas en [0, 1] "
          f"(rango {min(fw['probabilities']):.4f}-{max(fw['probabilities']):.4f})")
    bw = result["backward"]
    print(f"Backward: {bw['weight_tensors_changed']}/{bw['weight_tensors_total']} tensores de pesos cambiaron; "
          f"pérdida finita; callbacks {'OK' if bw['callbacks_ok'] else 'FALLARON'}")
    print(f"Guardar/cargar modelo de prueba (.keras temporal): {'OK' if result['save_load_ok'] else 'FALLÓ'}")
    if "metadata_path" in result:
        print(f"Metadatos: {result['metadata_path']} (estado: construido, compilado, probado técnicamente)")
    print("AVISO: el modelo NO está entrenado; sus predicciones no clasifican taparroscas.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento de la CNN de taparroscas.")
    parser.add_argument("--smoke-test", action="store_true", help="prueba técnica con pocos lotes")
    parser.add_argument("--no-metadata", action="store_true", help="no actualizar models/metadata.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.smoke_test:
        print("El entrenamiento completo está reservado para la Fase 6. "
              "Use: python -m software.train --smoke-test")
        return 2
    try:
        result = smoke_test(write_metadata=not args.no_metadata)
    except (dp.PipelineError, RuntimeError, cnn.PredictionCheckError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print_smoke(result)
    ok = result["save_load_ok"] and result["backward"]["callbacks_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
