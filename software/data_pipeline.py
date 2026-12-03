"""Pipeline de datos de la CNN con ``tf.data``.

Fuente de verdad: los manifiestos de la Fase 4 (``dataset/splits/train.csv``,
``validation.csv`` y ``test.csv``). Aquí NO se crean divisiones nuevas ni
aleatorias; se leen tal cual y se verifica que no haya fuga entre conjuntos.

Flujo por imagen (idéntico para entrenamiento, validación, prueba e inferencia):

    archivo -> cv2.imdecode (BGR) -> image_processing.prepare_for_model
            -> recorte ROI / cuadrado sin deformar / 128x128 / RGB uint8
            -> float32 en [0, 255]

La normalización a [0, 1] NO se hace aquí: la realiza la capa ``Rescaling``
del modelo. Así la inferencia en tiempo real usa exactamente la misma ruta.

Relación de aspecto: si la imagen tiene ROI registrada (cuadrada) se recorta;
si no, se hace cuadrada con ``config.ASPECT_STRATEGY`` (``pad`` por defecto:
bandas negras, sin perder píxeles) antes de redimensionar. Nunca se estira.

Etiquetas: ``config.CLASS_MAPPING`` (buenas = 1, malas = 0); nunca el orden
alfabético. Se verifica que ``class_id`` del manifiesto coincida con el mapeo.

La lectura usa OpenCV (vía ``tf.numpy_function``) porque ``tf.io.decode_image``
no admite WEBP ni rutas con acentos en Windows.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from software import config
from software.dataset_manager import read_image
from software.dataset_split import SPLIT_NAMES, check_leakage
from software.image_processing import ImageError, parse_roi, prepare_for_model
from software.preprocessing import CapROI, preprocess_cap_image

REQUIRED_COLUMNS = ("image_id", "relative_path", "label", "class_id", "cap_id", "group_id")


class PipelineError(ValueError):
    """Error en manifiestos, imágenes o configuración del pipeline."""


class EmptyDatasetError(PipelineError):
    """El manifiesto existe pero no contiene imágenes."""


@dataclass(frozen=True)
class Sample:
    """Una imagen lista para el pipeline."""

    path: Path
    label: int
    roi: str          # "x,y,w,h" o "" (sin ROI)
    image_id: str


# ---------------------------------------------------------------------------
# Manifiestos
# ---------------------------------------------------------------------------

def read_manifest(path: Path) -> list[dict]:
    """Lee un manifiesto CSV y valida sus columnas. No valida archivos."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(
            f"No existe el manifiesto {path}. Genere la división con: python -m scripts.split_dataset")
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    columns = reader.fieldnames or []
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise PipelineError(f"Manifiesto {path.name} inválido: faltan las columnas {missing}.")
    rows = list(reader)
    if not rows:
        raise EmptyDatasetError(f"El manifiesto {path.name} no contiene imágenes.")
    return rows


def validate_rows(
    rows: list[dict],
    dataset_dir: Path = config.DATASET_DIR,
    name: str = "manifiesto",
    check_files: bool = True,
) -> list[Sample]:
    """Valida etiquetas, mapeo, duplicados, ROI y existencia de archivos.

    Lanza ``PipelineError`` con TODOS los problemas encontrados (no solo el primero).
    """
    dataset_dir = Path(dataset_dir)
    problems: list[str] = []
    samples: list[Sample] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=2):            # fila 1 = encabezado
        where = f"{name} fila {i}"
        label = (row.get("label") or "").strip()
        if label not in config.CLASS_MAPPING:
            problems.append(f"{where}: etiqueta desconocida '{label}'")
            continue
        expected = config.CLASS_MAPPING[label]
        if str(row.get("class_id", "")).strip() != str(expected):
            problems.append(f"{where}: class_id '{row.get('class_id')}' no coincide con {label}={expected}")
            continue
        image_id = row.get("image_id", "")
        if image_id in seen:
            problems.append(f"{where}: image_id duplicado '{image_id}'")
            continue
        seen.add(image_id)
        rel = (row.get("relative_path") or "").strip()
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            problems.append(f"{where}: ruta relativa inválida '{rel}'")
            continue
        path = dataset_dir / rel
        if Path(rel).suffix.lower() not in config.IMAGE_EXTENSIONS:
            problems.append(f"{where}: extensión no admitida '{rel}'")
            continue
        if check_files and not path.is_file():
            problems.append(f"{where}: no existe el archivo {rel}")
            continue
        roi = (row.get("roi") or "").strip()
        try:
            parse_roi(roi)
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue
        samples.append(Sample(path, expected, roi, image_id))
    if problems:
        resumen = "; ".join(problems[:10]) + (f" ... (+{len(problems) - 10})" if len(problems) > 10 else "")
        raise PipelineError(f"{len(problems)} problema(s) en {name}: {resumen}")
    return samples


def check_split_leakage(splits: dict[str, list[dict]]) -> None:
    """Falla si una imagen, ruta, grupo o taparrosca aparece en más de un conjunto."""
    problems = check_leakage({n: rows for n, rows in splits.items()})
    owner: dict[str, str] = {}
    for split, rows in splits.items():
        for row in rows:
            rel = row["relative_path"]
            if rel in owner and owner[rel] != split:
                problems.append(f"archivo '{rel}' en {owner[rel]} y {split}")
            owner.setdefault(rel, split)
    if problems:
        raise PipelineError("Fuga de datos entre conjuntos: " + "; ".join(problems[:10]))


def split_is_stale(splits_dir: Path = config.SPLITS_DIR, metadata_csv: Path = config.METADATA_CSV) -> bool:
    """True si ``images.csv`` cambió después de generar la división."""
    cfg = Path(splits_dir) / "split_config.json"
    if not cfg.is_file() or not Path(metadata_csv).is_file():
        return False
    recorded = json.loads(cfg.read_text(encoding="utf-8")).get("metadata_sha256")
    current = hashlib.sha256(Path(metadata_csv).read_bytes()).hexdigest()
    return bool(recorded) and recorded != current


def load_split_samples(
    names: tuple[str, ...] = ("train", "validation"),
    splits_dir: Path = config.SPLITS_DIR,
    dataset_dir: Path = config.DATASET_DIR,
    check_files: bool = True,
) -> dict[str, list[Sample]]:
    """Lee y valida los manifiestos indicados, verificando fuga contra TODOS los existentes.

    El entrenamiento pide solo ``train`` y ``validation``; ``test`` se lee
    únicamente para comprobar que no comparte imágenes con los otros dos.
    """
    unknown = [n for n in names if n not in SPLIT_NAMES]
    if unknown:
        raise PipelineError(f"Conjuntos desconocidos: {unknown}")
    splits_dir = Path(splits_dir)
    raw: dict[str, list[dict]] = {}
    for name in SPLIT_NAMES:
        path = splits_dir / f"{name}.csv"
        if name in names:
            raw[name] = read_manifest(path)
        elif path.is_file():                             # solo para verificar fuga
            try:
                raw[name] = read_manifest(path)
            except EmptyDatasetError:
                pass
    check_split_leakage(raw)
    return {n: validate_rows(raw[n], dataset_dir, n, check_files) for n in names}


# ---------------------------------------------------------------------------
# Carga de imágenes
# ---------------------------------------------------------------------------

def load_image(
    path: Path,
    roi: str = "",
    size: tuple[int, int] = config.IMAGE_SIZE,
    aspect_strategy: str = config.ASPECT_STRATEGY,
    preprocessing: CapROI | None = None,
) -> np.ndarray:
    """Lee y preprocesa una imagen (RGB ``uint8``, forma ``size + (3,)``)."""
    image = read_image(Path(path))
    if image is None:
        raise PipelineError(f"No se pudo leer o decodificar la imagen {path}.")
    try:
        if preprocessing is not None:
            out = preprocess_cap_image(image, size=size, crop=preprocessing)
        else:
            out = prepare_for_model(image, parse_roi(roi), size, aspect_strategy)
    except (ImageError, ValueError) as exc:
        raise PipelineError(f"Imagen inválida {path}: {exc}") from exc
    if out.shape != (size[0], size[1], 3):
        raise PipelineError(f"Dimensiones inesperadas {out.shape} en {path}.")
    return out


def verify_images(samples: list[Sample], size: tuple[int, int] = config.IMAGE_SIZE) -> None:
    """Decodifica cada imagen una vez antes de entrenar para fallar con un mensaje claro."""
    bad = []
    for s in samples:
        try:
            load_image(s.path, s.roi, size)
        except PipelineError as exc:
            bad.append(str(exc))
    if bad:
        raise PipelineError(f"{len(bad)} imagen(es) inválida(s): " + "; ".join(bad[:5]))


def make_dataset(
    samples: list[Sample],
    batch_size: int = config.BATCH_SIZE,
    training: bool = False,
    augmentation=None,
    image_size: tuple[int, int] = config.IMAGE_SIZE,
    aspect_strategy: str = config.ASPECT_STRATEGY,
    seed: int = config.RANDOM_SEED,
    preprocessing: CapROI | None = None,
) -> tf.data.Dataset:
    """Crea un ``tf.data.Dataset`` de lotes ``(imágenes float32 0-255, etiquetas (n, 1))``.

    - ``training=True``: mezcla (solo aquí) y aplica ``augmentation`` si se da.
    - ``training=False`` (validación/prueba): orden fijo y sin aumento; pasar
      ``augmentation`` en este modo es un error.
    """
    if not samples:
        raise EmptyDatasetError("No hay imágenes para construir el dataset.")
    if batch_size <= 0:
        raise PipelineError("batch_size debe ser positivo.")
    if augmentation is not None and not training:
        raise PipelineError("El aumento de datos solo se permite en el conjunto de entrenamiento.")

    height, width = image_size
    paths = [str(s.path) for s in samples]
    labels = np.array([[s.label] for s in samples], dtype=np.float32)
    rois = [s.roi for s in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, rois, labels))
    if training:
        ds = ds.shuffle(len(samples), seed=seed, reshuffle_each_iteration=True)

    def _load(path: bytes, roi: bytes) -> np.ndarray:
        return load_image(path.decode("utf-8"), roi.decode("utf-8"), (height, width), aspect_strategy,
                          preprocessing).astype(np.float32, copy=False)

    def _map(path, roi, label):
        image = tf.numpy_function(_load, [path, roi], tf.float32, name="leer_imagen")
        image.set_shape((height, width, 3))
        return image, label

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    ds = ds.batch(batch_size)
    if training and augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# Estadísticas
# ---------------------------------------------------------------------------

def class_counts(samples: list[Sample]) -> dict[str, int]:
    counts = {name: 0 for name in config.CLASS_MAPPING}
    for s in samples:
        counts[config.LABEL_TO_CLASS[s.label]] += 1
    return counts


def compute_class_weights(samples: list[Sample]) -> dict[int, float]:
    """Pesos ``n / (2 * n_c)`` calculados SOLO con entrenamiento (compensan desbalance)."""
    counts = class_counts(samples)
    total = sum(counts.values())
    if any(v == 0 for v in counts.values()):
        raise PipelineError(f"El entrenamiento necesita ambas clases; conteos: {counts}")
    return {config.CLASS_MAPPING[name]: total / (2 * n) for name, n in counts.items()}
