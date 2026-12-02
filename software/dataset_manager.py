"""Administración central del dataset de taparroscas.

``DatasetManager`` mantiene sincronizadas las imágenes de ``dataset/buenas`` y
``dataset/malas`` con el registro de metadatos ``dataset/metadata/images.csv``.
Todas las altas, bajas y correcciones deben pasar por esta clase para que los
archivos y los metadatos no se desincronicen.

Importar el módulo no crea carpetas ni lee archivos.

Decisiones de diseño:
- Las rutas de los metadatos son relativas a la carpeta del dataset
  (por ejemplo ``buenas/buenas_20261201_221500_3f9a1c.jpg``).
- El CSV se reescribe completo en un archivo temporal y se reemplaza de forma
  atómica (``os.replace``): una interrupción nunca deja el CSV a medias.
- Si falla el guardado de los metadatos, la imagen recién escrita se elimina
  (o el movimiento se revierte) para no dejar archivos huérfanos.
- Las importaciones copian los bytes originales sin recomprimir.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from software import config
from software.image_processing import Rect, validate_image

# Columnas del registro de metadatos (las 14 mínimas + roi y nombre original).
METADATA_FIELDS: list[str] = [
    "image_id",
    "cap_id",
    "lot_id",
    "filename",
    "relative_path",
    "label",
    "class_id",
    "width",
    "height",
    "capture_date",
    "source",
    "sha256",
    "defect_type",
    "roi",                 # "x,y,w,h" de la región de inspección (solo capturas)
    "original_filename",   # nombre del archivo original (solo importaciones)
    "notes",
]

SOURCE_CAMERA = "camara"
SOURCE_IMPORT = "importacion"

# Nombre esperado: <clase>_<AAAAMMDD>_<HHMMSS>_<6 hex>.<extensión>
FILENAME_PATTERN = re.compile(r"^(buenas|malas)_\d{8}_\d{6}_[0-9a-f]{6}\.(jpg|jpeg|png|bmp|webp)$")
CAP_ID_PATTERN = re.compile(r"^tapa_(\d+)$")
ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-.]+$")  # cap_id / lot_id permitidos

STATUS_ACCEPTED = "aceptada"
STATUS_SKIPPED = "omitida"
STATUS_REJECTED = "rechazada"

_REPLACE_RETRIES = 5  # OneDrive, antivirus o Excel pueden bloquear el archivo un instante


class DatasetError(RuntimeError):
    """Error al guardar, mover o registrar imágenes del dataset."""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    """Huella SHA-256 de un contenido (detecta duplicados exactos)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Huella SHA-256 de un archivo, leído por bloques."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decodifica una imagen a BGR ``uint8``; devuelve ``None`` si no es válida."""
    if not data:
        return None
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def read_image(path: Path) -> np.ndarray | None:
    """Lee una imagen admitiendo rutas con acentos (``cv2.imread`` no lo hace en Windows)."""
    try:
        return decode_image_bytes(Path(path).read_bytes())
    except OSError:
        return None


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Escribe ``data`` en ``path`` mediante archivo temporal + reemplazo atómico."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError:
                if attempt == _REPLACE_RETRIES - 1:
                    raise
                time.sleep(0.2)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def roi_to_text(roi: Rect | None) -> str:
    return "" if roi is None else ",".join(str(int(v)) for v in roi)


def validate_label(label: str) -> str:
    if label not in config.CLASS_MAPPING:
        raise ValueError(f"Etiqueta desconocida: '{label}'. Use 'buenas' o 'malas'.")
    return label


def validate_defect(defect_type: str) -> str:
    if defect_type not in config.DEFECT_TYPES:
        opciones = ", ".join(config.DEFECT_TYPES)
        raise ValueError(f"Tipo de defecto desconocido: '{defect_type}'. Opciones: {opciones}.")
    return defect_type


def validate_identifier(value: str, name: str) -> str:
    """cap_id y lot_id: texto corto sin espacios ni separadores de ruta."""
    if not value or not ID_PATTERN.match(value):
        raise ValueError(f"{name} inválido: '{value}'. Use letras, números, '_', '-' o '.'.")
    return value


@dataclass
class ImportResult:
    """Resultado de importar un archivo."""

    source: Path
    status: str          # aceptada | omitida | rechazada
    reason: str = ""
    record: dict | None = None


@dataclass
class ImportSummary:
    """Resumen de una importación de carpeta."""

    results: list[ImportResult] = field(default_factory=list)
    dry_run: bool = False

    def count(self, status: str) -> int:
        return sum(1 for r in self.results if r.status == status)

    @property
    def accepted(self) -> int:
        return self.count(STATUS_ACCEPTED)

    @property
    def skipped(self) -> int:
        return self.count(STATUS_SKIPPED)

    @property
    def rejected(self) -> int:
        return self.count(STATUS_REJECTED)


# ---------------------------------------------------------------------------
# Administrador
# ---------------------------------------------------------------------------

class DatasetManager:
    """Administra imágenes y metadatos del dataset.

    Args:
        dataset_dir: carpeta raíz del dataset (por defecto ``dataset/``). Las
            pruebas usan una carpeta temporal.
    """

    def __init__(self, dataset_dir: Path = config.DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.metadata_dir = self.dataset_dir / "metadata"
        self.splits_dir = self.dataset_dir / "splits"
        self.metadata_csv = self.metadata_dir / "images.csv"
        self._records: list[dict] | None = None

    # --- Estructura -----------------------------------------------------------

    def class_dir(self, label: str) -> Path:
        return self.dataset_dir / validate_label(label)

    def required_dirs(self) -> list[Path]:
        return [self.class_dir(label) for label in config.CLASS_MAPPING] + [self.metadata_dir, self.splits_dir]

    def ensure_structure(self) -> None:
        """Crea las carpetas del dataset si no existen."""
        try:
            for directory in self.required_dirs():
                directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatasetError(f"No se pudieron crear las carpetas del dataset: {exc}") from exc

    def missing_dirs(self) -> list[Path]:
        """Carpetas obligatorias que no existen."""
        return [d for d in self.required_dirs() if not d.is_dir()]

    # --- Metadatos ---------------------------------------------------------------

    @property
    def records(self) -> list[dict]:
        """Registros de metadatos (se cargan del CSV la primera vez)."""
        if self._records is None:
            self._records = self._load()
        return self._records

    def reload(self) -> list[dict]:
        self._records = None
        return self.records

    def _load(self) -> list[dict]:
        if not self.metadata_csv.exists():
            return []
        try:
            text = self.metadata_csv.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise DatasetError(f"No se pudo leer {self.metadata_csv}: {exc}") from exc
        reader = csv.DictReader(io.StringIO(text))
        missing = [c for c in ("image_id", "relative_path", "label") if c not in (reader.fieldnames or [])]
        if missing:
            raise DatasetError(f"El archivo de metadatos no tiene las columnas: {', '.join(missing)}.")
        return [{name: (row.get(name) or "") for name in METADATA_FIELDS} for row in reader]

    def save(self) -> None:
        """Guarda los metadatos de forma atómica (UTF-8 con BOM para Excel)."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=METADATA_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.records)
        try:
            write_bytes_atomic(self.metadata_csv, buffer.getvalue().encode("utf-8-sig"))
        except OSError as exc:
            raise DatasetError(
                f"No se pudieron guardar los metadatos en {self.metadata_csv}: {exc}. "
                "Si el archivo está abierto en Excel, ciérralo e inténtalo de nuevo."
            ) from exc

    def get(self, image_id: str) -> dict:
        for record in self.records:
            if record["image_id"] == image_id:
                return record
        raise KeyError(f"No existe ninguna imagen con image_id '{image_id}'.")

    def find_by_sha(self, sha256: str) -> dict | None:
        return next((r for r in self.records if r["sha256"] == sha256), None)

    def absolute_path(self, record: dict) -> Path:
        return self.dataset_dir / Path(record["relative_path"])

    # --- Identificadores ---------------------------------------------------------

    @staticmethod
    def new_image_id() -> str:
        return f"img_{uuid.uuid4().hex[:12]}"

    def build_filename(self, label: str, extension: str, now: datetime | None = None) -> str:
        """Nombre único ``<clase>_<AAAAMMDD>_<HHMMSS>_<6 hex>.<ext>`` que no existe en disco."""
        now = now or datetime.now()
        extension = extension.lower().lstrip(".")
        while True:
            name = f"{label}_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.{extension}"
            if not (self.class_dir(label) / name).exists():
                return name

    def next_cap_id(self) -> str:
        """Siguiente identificador de taparrosca física: ``tapa_0001``, ``tapa_0002``..."""
        numbers = [int(m.group(1)) for r in self.records if (m := CAP_ID_PATTERN.match(r["cap_id"]))]
        return f"tapa_{max(numbers, default=0) + 1:04d}"

    def cap_label(self, cap_id: str) -> str | None:
        """Etiqueta ya registrada para una taparrosca física (``None`` si es nueva)."""
        if cap_id == config.PENDING_ID:
            return None
        return next((r["label"] for r in self.records if r["cap_id"] == cap_id), None)

    def _check_cap_label(self, cap_id: str, label: str, ignore_ids: set[str] = frozenset()) -> None:
        """Una taparrosca física no puede ser buena y mala a la vez."""
        if cap_id == config.PENDING_ID:
            return
        for record in self.records:
            if record["cap_id"] == cap_id and record["image_id"] not in ignore_ids and record["label"] != label:
                raise DatasetError(
                    f"La taparrosca '{cap_id}' ya está registrada como '{record['label']}'. "
                    "Registra una taparrosca nueva o corrige primero su etiqueta."
                )

    # --- Altas ---------------------------------------------------------------------

    def _store(self, data: bytes, label: str, extension: str, fields: dict, now: datetime) -> dict:
        """Escribe un archivo nuevo en la carpeta de su clase y lo registra.

        Si los metadatos no se pueden guardar, el archivo recién creado se borra.
        """
        self.ensure_structure()
        filename = self.build_filename(label, extension, now)
        path = self.class_dir(label) / filename
        try:
            with open(path, "xb") as handle:   # "x": nunca sobrescribe
                handle.write(data)
        except OSError as exc:
            raise DatasetError(f"No se pudo guardar la imagen {path}: {exc}") from exc
        if not path.is_file() or path.stat().st_size != len(data):
            path.unlink(missing_ok=True)
            raise DatasetError(f"La imagen no se guardó correctamente: {path}")

        record = {name: "" for name in METADATA_FIELDS}
        record.update(fields)
        record.update(
            image_id=self.new_image_id(),
            filename=filename,
            relative_path=f"{label}/{filename}",
            label=label,
            class_id=str(config.CLASS_MAPPING[label]),
            sha256=sha256_bytes(data),
        )
        self.records.append(record)
        try:
            self.save()
        except DatasetError:
            self.records.remove(record)
            path.unlink(missing_ok=True)
            raise
        return record

    def save_frame(
        self,
        frame: np.ndarray,
        label: str,
        cap_id: str,
        lot_id: str = config.PENDING_ID,
        defect_type: str | None = None,
        notes: str = "",
        roi: Rect | None = None,
        now: datetime | None = None,
    ) -> dict:
        """Guarda un fotograma de la cámara (completo, sin superposiciones) en su clase."""
        validate_label(label)
        validate_image(frame)
        validate_identifier(cap_id, "cap_id")
        validate_identifier(lot_id, "lot_id")
        defect_type = validate_defect(defect_type or config.DEFAULT_DEFECT[label])
        self._check_cap_label(cap_id, label)

        extension = config.DATASET_CAPTURE_FORMAT
        params = [cv2.IMWRITE_JPEG_QUALITY, config.DATASET_JPEG_QUALITY] if extension in ("jpg", "jpeg") else []
        ok, buffer = cv2.imencode(f".{extension}", frame, params)
        if not ok:
            raise DatasetError(f"OpenCV no pudo codificar la imagen en formato {extension}.")

        now = now or datetime.now()
        fields = {
            "cap_id": cap_id,
            "lot_id": lot_id,
            "width": str(frame.shape[1]),
            "height": str(frame.shape[0]),
            "capture_date": now.isoformat(timespec="seconds"),
            "source": SOURCE_CAMERA,
            "defect_type": defect_type,
            "roi": roi_to_text(roi),
            "notes": notes,
        }
        return self._store(buffer.tobytes(), label, extension, fields, now)

    def import_file(
        self,
        source: Path,
        label: str,
        cap_id: str = config.PENDING_ID,
        lot_id: str = config.PENDING_ID,
        defect_type: str | None = None,
        notes: str = "",
        dry_run: bool = False,
        seen_hashes: set[str] | None = None,
    ) -> ImportResult:
        """Valida y copia un archivo de imagen externo (el original no se modifica)."""
        validate_label(label)
        source = Path(source)
        extension = source.suffix.lower()
        if extension not in config.IMAGE_EXTENSIONS:
            return ImportResult(source, STATUS_SKIPPED, f"extensión no compatible ({extension or 'sin extensión'})")
        try:
            data = source.read_bytes()
        except OSError as exc:
            return ImportResult(source, STATUS_REJECTED, f"no se pudo leer el archivo: {exc}")
        if not data:
            return ImportResult(source, STATUS_REJECTED, "archivo vacío")
        image = decode_image_bytes(data)
        if image is None:
            return ImportResult(source, STATUS_REJECTED, "no es una imagen válida o está dañada")

        digest = sha256_bytes(data)
        existing = self.find_by_sha(digest)
        if existing is not None:
            return ImportResult(source, STATUS_SKIPPED, f"duplicado exacto de {existing['relative_path']}")
        if seen_hashes is not None:
            if digest in seen_hashes:
                return ImportResult(source, STATUS_SKIPPED, "duplicado exacto de otro archivo de esta importación")
            seen_hashes.add(digest)

        reason = ""
        if image.shape[1] < config.MIN_IMAGE_WIDTH or image.shape[0] < config.MIN_IMAGE_HEIGHT:
            reason = f"advertencia: resolución baja ({image.shape[1]}x{image.shape[0]})"
        if dry_run:
            return ImportResult(source, STATUS_ACCEPTED, reason or "se importaría")

        now = datetime.now()
        modified = datetime.fromtimestamp(source.stat().st_mtime)
        fields = {
            "cap_id": cap_id,
            "lot_id": lot_id,
            "width": str(image.shape[1]),
            "height": str(image.shape[0]),
            "capture_date": modified.isoformat(timespec="seconds"),  # fecha de modificación del original
            "source": SOURCE_IMPORT,
            "defect_type": validate_defect(defect_type or config.DEFAULT_DEFECT[label]),
            "original_filename": source.name,
            "notes": notes,
        }
        record = self._store(data, label, extension, fields, now)
        return ImportResult(source, STATUS_ACCEPTED, reason, record)

    def import_folder(
        self,
        source_dir: Path,
        label: str,
        recursive: bool = False,
        dry_run: bool = False,
        cap_id: str = config.PENDING_ID,
        lot_id: str = config.PENDING_ID,
        defect_type: str | None = None,
        notes: str = "",
    ) -> ImportSummary:
        """Importa todas las imágenes de una carpeta (y subcarpetas si ``recursive``)."""
        validate_label(label)
        validate_identifier(cap_id, "cap_id")
        validate_identifier(lot_id, "lot_id")
        if defect_type:
            validate_defect(defect_type)
        source_dir = Path(source_dir)
        if not source_dir.is_dir():
            raise DatasetError(f"La carpeta de origen no existe: {source_dir}")
        if source_dir.resolve().is_relative_to(self.dataset_dir.resolve()):
            raise DatasetError("No se puede importar desde una carpeta que está dentro del dataset.")
        self._check_cap_label(cap_id, label)

        pattern = source_dir.rglob("*") if recursive else source_dir.iterdir()
        files = sorted(p for p in pattern if p.is_file())
        summary = ImportSummary(dry_run=dry_run)
        seen: set[str] = set()
        for path in files:
            summary.results.append(
                self.import_file(path, label, cap_id, lot_id, defect_type, notes, dry_run, seen)
            )
        return summary

    # --- Bajas y correcciones -------------------------------------------------------

    def delete_image(self, image_id: str) -> None:
        """Elimina una imagen y su registro. Uso previsto: deshacer una captura recién tomada."""
        record = self.get(image_id)
        self.records.remove(record)
        try:
            self.save()
        except DatasetError:
            self.records.append(record)
            raise
        self.absolute_path(record).unlink(missing_ok=True)

    def relabel(self, image_id: str, new_label: str, defect_type: str | None = None) -> dict:
        """Cambia la etiqueta de una imagen moviendo el archivo a la carpeta correcta.

        El archivo se renombra con el prefijo de la nueva clase. Si los metadatos
        no se pueden guardar, el movimiento se revierte.
        """
        validate_label(new_label)
        record = self.get(image_id)
        if record["label"] == new_label:
            return record
        self._check_cap_label(record["cap_id"], new_label, ignore_ids={image_id})
        return self._relabel_records([record], new_label, defect_type)[0]

    def relabel_cap(self, cap_id: str, new_label: str, defect_type: str | None = None) -> list[dict]:
        """Cambia la etiqueta de todas las fotos de una taparrosca física."""
        validate_label(new_label)
        records = [r for r in self.records if r["cap_id"] == cap_id and r["label"] != new_label]
        if cap_id == config.PENDING_ID:
            raise DatasetError("No se puede reetiquetar el grupo 'pendiente' completo; use image_id.")
        return self._relabel_records(records, new_label, defect_type)

    def _relabel_records(self, records: list[dict], new_label: str, defect_type: str | None) -> list[dict]:
        defect = validate_defect(defect_type or config.DEFAULT_DEFECT[new_label])
        backup = [dict(r) for r in records]
        moves: list[tuple[Path, Path]] = []
        try:
            self.ensure_structure()
            for record in records:
                old_path = self.absolute_path(record)
                if not old_path.is_file():
                    raise DatasetError(f"No existe el archivo {old_path}; ejecute la validación del dataset.")
                old_prefix = record["label"] + "_"
                suffix = record["filename"][len(old_prefix):] if record["filename"].startswith(old_prefix) else record["filename"]
                new_name = f"{new_label}_{suffix}"
                new_path = self.class_dir(new_label) / new_name
                if new_path.exists():
                    new_name = self.build_filename(new_label, old_path.suffix)
                    new_path = self.class_dir(new_label) / new_name
                os.replace(old_path, new_path)
                moves.append((old_path, new_path))
                record.update(
                    filename=new_name,
                    relative_path=f"{new_label}/{new_name}",
                    label=new_label,
                    class_id=str(config.CLASS_MAPPING[new_label]),
                    defect_type=defect,
                )
            self.save()
        except (OSError, DatasetError) as exc:
            for old_path, new_path in reversed(moves):
                os.replace(new_path, old_path)
            for record, original in zip(records, backup):
                record.clear()
                record.update(original)
            if isinstance(exc, DatasetError):
                raise
            raise DatasetError(f"No se pudo cambiar la etiqueta: {exc}") from exc
        return records

    def update_record(
        self,
        image_id: str,
        *,
        cap_id: str | None = None,
        lot_id: str | None = None,
        defect_type: str | None = None,
        notes: str | None = None,
    ) -> dict:
        """Actualiza campos auxiliares (taparrosca, lote, defecto, notas) de una imagen."""
        record = self.get(image_id)
        changes: dict[str, str] = {}
        if cap_id is not None:
            changes["cap_id"] = validate_identifier(cap_id, "cap_id")
            self._check_cap_label(cap_id, record["label"], ignore_ids={image_id})
        if lot_id is not None:
            changes["lot_id"] = validate_identifier(lot_id, "lot_id")
        if defect_type is not None:
            changes["defect_type"] = validate_defect(defect_type)
        if notes is not None:
            changes["notes"] = notes
        backup = dict(record)
        record.update(changes)
        try:
            self.save()
        except DatasetError:
            record.clear()
            record.update(backup)
            raise
        return record

    # --- Estadísticas -------------------------------------------------------------------

    def stats(self) -> dict:
        """Conteos básicos del dataset a partir de los metadatos."""
        records = self.records
        total = len(records)
        by_label = {label: sum(1 for r in records if r["label"] == label) for label in config.CLASS_MAPPING}
        caps = {r["cap_id"] for r in records if r["cap_id"] != config.PENDING_ID}
        lots = {r["lot_id"] for r in records if r["lot_id"] != config.PENDING_ID}
        caps_by_label = {
            label: len({r["cap_id"] for r in records if r["label"] == label and r["cap_id"] != config.PENDING_ID})
            for label in config.CLASS_MAPPING
        }
        defects: dict[str, int] = {}
        for r in records:
            if r["label"] == "malas":
                defects[r["defect_type"]] = defects.get(r["defect_type"], 0) + 1
        return {
            "total_images": total,
            "images_by_label": by_label,
            "percent_by_label": {k: (round(100 * v / total, 2) if total else 0.0) for k, v in by_label.items()},
            "physical_caps": len(caps),
            "physical_caps_by_label": caps_by_label,
            "lots": len(lots),
            "pending_cap_id": sum(1 for r in records if r["cap_id"] == config.PENDING_ID),
            "pending_lot_id": sum(1 for r in records if r["lot_id"] == config.PENDING_ID),
            "defect_types_malas": defects,
            "sources": {s: sum(1 for r in records if r["source"] == s) for s in (SOURCE_CAMERA, SOURCE_IMPORT)},
        }
