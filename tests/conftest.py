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
