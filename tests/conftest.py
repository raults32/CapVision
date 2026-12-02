"""Utilidades compartidas por las pruebas del dataset.

Las imágenes son SINTÉTICAS (ruido aleatorio) y se crean en carpetas
temporales de pytest: nunca se escriben en el dataset real.
"""

import cv2
import numpy as np
import pytest

from software.dataset_manager import DatasetManager


def synthetic_image(seed: int = 0, width: int = 320, height: int = 240, low: int = 60, high: int = 200) -> np.ndarray:
    """Imagen BGR con textura (nítida y de brillo medio)."""
    return np.random.default_rng(seed).integers(low, high, (height, width, 3), dtype=np.uint8)


def encode(image: np.ndarray, extension: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(extension, image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def make_image():
    return synthetic_image


@pytest.fixture
def write_image():
    """Escribe una imagen sintética en disco y devuelve la ruta."""
    def _write(path, image=None, seed=0, extension=None):
        image = synthetic_image(seed) if image is None else image
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode(image, extension or path.suffix))
        return path
    return _write


@pytest.fixture
def manager(tmp_path):
    """DatasetManager sobre una carpeta temporal con la estructura creada."""
    m = DatasetManager(tmp_path / "dataset")
    m.ensure_structure()
    return m


# --- Fase 5: manifiestos de división sintéticos --------------------------------

SPLIT_HEADER = ["image_id", "relative_path", "label", "class_id", "cap_id", "lot_id", "group_id", "roi"]


def write_manifest(path, rows, header=SPLIT_HEADER):
    """Escribe un manifiesto CSV como los de la Fase 4."""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def split_env(tmp_path, write_image):
    """Dataset temporal con 3 tapas por clase en train y 1 en validation/test.

    Las 'buenas' son claras y las 'malas' oscuras para poder distinguirlas.
    Devuelve ``(dataset_dir, splits_dir, rows_por_conjunto)``.
    """
    dataset_dir = tmp_path / "dataset"
    splits_dir = dataset_dir / "splits"
    plan = {"train": 3, "validation": 1, "test": 1}
    rows: dict[str, list[dict]] = {}
    n = 0
    for split, caps in plan.items():
        rows[split] = []
        for label, class_id, (low, high) in (("buenas", 1, (150, 250)), ("malas", 0, (10, 100))):
            for _ in range(caps):
                n += 1
                rel = f"{label}/{label}_{n:03d}.png"
                write_image(dataset_dir / rel, synthetic_image(n, low=low, high=high))
                rows[split].append({
                    "image_id": f"img_{n:03d}", "relative_path": rel, "label": label,
                    "class_id": str(class_id), "cap_id": f"tapa_{n:04d}", "lot_id": "lote_01",
                    "group_id": f"tapa_{n:04d}", "roi": "",
                })
        write_manifest(splits_dir / f"{split}.csv", rows[split])
    return dataset_dir, splits_dir, rows


@pytest.fixture
def manifest_writer():
    return write_manifest


# --- Fase 6: dataset temporal completo (metadatos + división de la Fase 4) ------

@pytest.fixture(scope="session")
def phase6_dataset(tmp_path_factory):
    """Dataset SINTÉTICO en una carpeta temporal, creado con DatasetManager y dataset_split.

    14 taparroscas por clase (buenas claras, malas oscuras) para que una red
    pequeña aprenda algo en pocas épocas. Solo sirve para pruebas técnicas:
    sus métricas no dicen nada del desempeño real.
    """
    from software.dataset_split import split_records, write_split
    root = tmp_path_factory.mktemp("fase6")
    manager = DatasetManager(root / "dataset")
    manager.ensure_structure()
    n = 0
    for label, (low, high) in (("buenas", (140, 240)), ("malas", (45, 140))):
        for _ in range(14):
            n += 1
            manager.save_frame(synthetic_image(n, low=low, high=high), label, f"tapa_{n:04d}", lot_id="lote_01",
                               defect_type="grieta" if label == "malas" else None)
    write_split(split_records(manager.records), manager.splits_dir, manager.metadata_csv)
    return manager.dataset_dir


# ---------------------------------------------------------------------------
# Fase 7: modelo SINTÉTICO para probar la inferencia
# ---------------------------------------------------------------------------
# No es un modelo de taparroscas: su score depende solo del brillo medio
# (score = sigmoid(10 * brillo_normalizado - 5)). Sirve para comprobar la
# mecánica (carga, preprocesamiento, umbral, errores), NUNCA como evidencia de
# precisión. Usa entrada 32x32 a propósito: la inferencia debe leer la
# resolución del modelo y no suponer 128x128.

TEST_INPUT_SIDE = 32
TEST_THRESHOLD = 0.6


def build_brightness_model(side: int = TEST_INPUT_SIDE, rescaling: bool = True):
    import keras

    inputs = keras.Input((side, side, 3), name="imagen_rgb")
    x = keras.layers.Rescaling(1.0 / 255, name="normalizacion")(inputs) if rescaling else inputs
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    out = keras.layers.Dense(1, activation="sigmoid", name="prob_buena")(x)
    model = keras.Model(inputs, out)
    model.get_layer("prob_buena").set_weights([np.full((3, 1), 10.0 / 3, np.float32), np.array([-5.0], np.float32)])
    return model


def inference_metadata(model_file: str = "modelo_taparroscas.keras", **overrides) -> dict:
    meta = {
        "model_name": "taparroscas_cnn",
        "architecture_version": "prueba",
        "experiment_id": "run_prueba_sintetica",
        "input": {"height": TEST_INPUT_SIDE, "width": TEST_INPUT_SIDE, "channels": 3, "color_order": "RGB"},
        "class_mapping": {"buenas": 1, "malas": 0},
        "preprocessing": {"aspect_strategy": "pad"},
        "decision_threshold": TEST_THRESHOLD,
        "threshold_status": "max_fpr",
        "states": ["construido", "compilado", "entrenado", "validado"],
        "trained": True,
        "validated": True,
        "model_file": model_file,
        "model_status": "experimental",
    }
    meta.update(overrides)
    return meta


@pytest.fixture(scope="session")
def brightness_model_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("modelo_sintetico") / "modelo_taparroscas.keras"
    build_brightness_model().save(path)
    return path


@pytest.fixture
def inference_model(tmp_path, brightness_model_file):
    """Fábrica: copia el modelo sintético a ``tmp/models`` con metadatos modificables."""
    import json
    import shutil

    from software.model_loader import clear_cache

    clear_cache()

    def _make(companions: bool = True, **meta_overrides):
        folder = tmp_path / "models"
        folder.mkdir(exist_ok=True)
        target = folder / "modelo_taparroscas.keras"
        shutil.copy2(brightness_model_file, target)
        meta = inference_metadata(**meta_overrides)
        (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        if companions:
            (folder / "class_mapping.json").write_text(json.dumps(
                {"class_mapping": {"buenas": 1, "malas": 0}, "threshold": meta["decision_threshold"]}), encoding="utf-8")
            (folder / "evaluation_summary.json").write_text(json.dumps(
                {"experiment_id": meta.get("experiment_id"), "threshold": meta["decision_threshold"]}), encoding="utf-8")
        return target

    yield _make
    clear_cache()


def gray_image(value: int, width: int = 320, height: int = 240) -> np.ndarray:
    """Imagen BGR de brillo uniforme con un poco de textura (alto = 'buena' para el modelo sintético)."""
    rng = np.random.default_rng(value)
    noise = rng.integers(-8, 9, (height, width, 3))
    return np.clip(value + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Fase 8: escenas SIMULADAS para la inspección en tiempo real
# ---------------------------------------------------------------------------
# Fondo gris uniforme con ruido y "tapas" dibujadas con OpenCV. Sirven para
# probar la lógica (presencia, estados, conteo), NO la exactitud real.

SCENE_W, SCENE_H = 320, 240


def scene(cap_value=None, center=None, radius=40, seed=0, background=90, extra=None):
    """Fotograma BGR: fondo + disco opcional (``cap_value`` = gris del disco)."""
    rng = np.random.default_rng(seed)
    frame = np.full((SCENE_H, SCENE_W, 3), background, np.uint8)
    if cap_value is not None:
        cx, cy = center or (SCENE_W // 2, SCENE_H // 2)
        cv2.circle(frame, (cx, cy), radius, (cap_value,) * 3, -1)
    if extra is not None:
        extra(frame)
    noise = rng.integers(-3, 4, frame.shape)
    return np.clip(frame.astype(int) + noise, 0, 255).astype(np.uint8)
