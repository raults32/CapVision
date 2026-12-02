"""Validación del dataset: integridad, consistencia y calidad orientativa.

El validador NUNCA modifica ni elimina imágenes: solo genera una lista de
incidencias para que una persona las revise.

Severidades:
- ``error``: impide usar el dataset tal como está (archivo dañado, etiqueta
  contradictoria, metadatos desincronizados). La división se bloquea.
- ``advertencia``: conviene revisarlo (oscura, desenfocada, duplicada...).

Indicadores de calidad (umbrales orientativos en ``config.py``):
- Brillo: media de la imagen en escala de grises (0-255).
- Enfoque: varianza del Laplaciano; valores bajos indican pocos bordes
  nítidos. Depende de la escena, por eso es solo una sospecha.
- Casi duplicados: *difference hash* (dHash) de 64 bits y distancia de Hamming.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from software import config
from software.dataset_manager import FILENAME_PATTERN, DatasetManager, decode_image_bytes, sha256_bytes

ERROR = "error"
WARNING = "advertencia"

# Código -> (severidad, descripción para reportes)
ISSUE_CODES: dict[str, tuple[str, str]] = {
    "archivo_vacio": (ERROR, "Archivo vacío"),
    "formato_no_compatible": (ERROR, "Formato no compatible"),
    "imagen_corrupta": (ERROR, "Imagen corrupta o ilegible"),
    "archivo_inexistente": (ERROR, "Metadatos que apuntan a un archivo inexistente"),
    "sin_metadatos": (ERROR, "Archivo sin metadatos"),
    "etiqueta_inconsistente": (ERROR, "Etiqueta inconsistente (carpeta, clase o class_id)"),
    "tapa_con_etiquetas_distintas": (ERROR, "Una taparrosca física con fotos buenas y malas"),
    "duplicado_con_etiquetas_distintas": (ERROR, "Misma foto registrada como buena y mala"),
    "metadato_invalido": (ERROR, "Metadato inválido o repetido"),
    "duplicado_exacto": (WARNING, "Duplicado exacto (SHA-256)"),
    "posible_casi_duplicado": (WARNING, "Fotos casi idénticas de taparroscas distintas"),
    "resolucion_baja": (WARNING, "Resolución inferior a la mínima"),
    "muy_oscura": (WARNING, "Posible subexposición"),
    "muy_clara": (WARNING, "Posible sobreexposición"),
    "posible_desenfoque": (WARNING, "Posible desenfoque"),
    "nombre_incorrecto": (WARNING, "Nombre de archivo fuera del formato"),
    "archivo_modificado": (WARNING, "El archivo cambió desde que se registró"),
    "pendiente_asignacion": (WARNING, "Taparrosca física sin asignar"),
    "defecto_sin_determinar": (WARNING, "Taparrosca mala sin tipo de defecto"),
}

# Incidencias que cuentan como "pendientes de revisión" en los reportes.
REVIEW_CODES = {"pendiente_asignacion", "defecto_sin_determinar", "posible_casi_duplicado", "archivo_modificado"}


@dataclass
class Issue:
    code: str
    message: str
    relative_path: str = ""
    image_id: str = ""

    @property
    def severity(self) -> str:
        return ISSUE_CODES[self.code][0]

    def to_dict(self) -> dict:
        return {"severity": self.severity, **asdict(self)}


@dataclass
class ImageMetrics:
    relative_path: str
    image_id: str
    label: str
    width: int
    height: int
    brightness: float
    blur: float
    sha256: str
    dhash: int


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    metrics: list[ImageMetrics] = field(default_factory=list)
    files_checked: int = 0
    records_checked: int = 0

    def add(self, code: str, message: str, relative_path: str = "", image_id: str = "") -> None:
        self.issues.append(Issue(code, message, relative_path, image_id))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    def counts_by_code(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for issue in self.issues:
            counts[issue.code] += 1
        return dict(counts)

    def paths_with(self, *codes: str) -> set[str]:
        """Rutas (relativas) que tienen alguna de las incidencias indicadas."""
        return {i.relative_path for i in self.issues if i.code in codes and i.relative_path}

    def to_dict(self) -> dict:
        return {
            "files_checked": self.files_checked,
            "records_checked": self.records_checked,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "counts_by_code": self.counts_by_code(),
            "issues": [i.to_dict() for i in self.issues],
        }


# ---------------------------------------------------------------------------
# Indicadores de calidad
# ---------------------------------------------------------------------------

def to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def brightness(image: np.ndarray) -> float:
    """Brillo medio (0 = negro, 255 = blanco)."""
    return float(to_gray(image).mean())


def blur_score(image: np.ndarray, analysis_width: int = config.QUALITY_ANALYSIS_WIDTH) -> float:
    """Varianza del Laplaciano tras reducir la imagen a un ancho fijo.

    Reducir primero hace que el valor sea comparable entre resoluciones distintas.
    """
    gray = to_gray(image)
    if gray.shape[1] > analysis_width:
        scale = analysis_width / gray.shape[1]
        gray = cv2.resize(gray, (analysis_width, max(1, round(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash de 64 bits: compara cada píxel con su vecino derecho."""
    small = cv2.resize(to_gray(image), (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------

def _check_file(path: Path, rel: str, image_id: str, label: str, report: ValidationReport) -> ImageMetrics | None:
    """Comprueba un archivo y calcula sus indicadores. Devuelve ``None`` si no es utilizable."""
    if path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        report.add("formato_no_compatible", f"Extensión no compatible: {path.suffix or '(ninguna)'}", rel, image_id)
        return None
    try:
        data = path.read_bytes()
    except OSError as exc:
        report.add("imagen_corrupta", f"No se pudo leer: {exc}", rel, image_id)
        return None
    if not data:
        report.add("archivo_vacio", "El archivo tiene 0 bytes.", rel, image_id)
        return None
    image = decode_image_bytes(data)
    if image is None:
        report.add("imagen_corrupta", "OpenCV no puede decodificar la imagen.", rel, image_id)
        return None

    height, width = image.shape[:2]
    if width < config.MIN_IMAGE_WIDTH or height < config.MIN_IMAGE_HEIGHT:
        report.add("resolucion_baja", f"{width}x{height} < {config.MIN_IMAGE_WIDTH}x{config.MIN_IMAGE_HEIGHT}", rel, image_id)
    value = brightness(image)
    if value < config.BRIGHTNESS_MIN:
        report.add("muy_oscura", f"Brillo medio {value:.1f} < {config.BRIGHTNESS_MIN}", rel, image_id)
    elif value > config.BRIGHTNESS_MAX:
        report.add("muy_clara", f"Brillo medio {value:.1f} > {config.BRIGHTNESS_MAX}", rel, image_id)
    sharpness = blur_score(image)
    if sharpness < config.BLUR_THRESHOLD:
        report.add("posible_desenfoque", f"Varianza del Laplaciano {sharpness:.1f} < {config.BLUR_THRESHOLD}", rel, image_id)
    return ImageMetrics(rel, image_id, label, width, height, round(value, 2), round(sharpness, 2),
                        sha256_bytes(data), dhash(image))


def _check_record_fields(record: dict, report: ValidationReport) -> None:
    rel, image_id = record["relative_path"], record["image_id"]
    label = record["label"]
    if label not in config.CLASS_MAPPING:
        report.add("etiqueta_inconsistente", f"Etiqueta desconocida '{label}'.", rel, image_id)
        return
    if record["class_id"] != str(config.CLASS_MAPPING[label]):
        report.add("etiqueta_inconsistente",
                   f"class_id {record['class_id']} no corresponde a '{label}' ({config.CLASS_MAPPING[label]}).", rel, image_id)
    folder = Path(rel).parent.name
    if folder != label:
        report.add("etiqueta_inconsistente", f"Etiqueta '{label}' pero el archivo está en '{folder}/'.", rel, image_id)
    if Path(rel).name != record["filename"]:
        report.add("metadato_invalido", "filename no coincide con relative_path.", rel, image_id)
    if not FILENAME_PATTERN.match(record["filename"]) or not record["filename"].startswith(label + "_"):
        report.add("nombre_incorrecto", f"'{record['filename']}' no sigue el formato <clase>_<fecha>_<hora>_<id>.", rel, image_id)
    if record["defect_type"] not in config.DEFECT_TYPES:
        report.add("metadato_invalido", f"Tipo de defecto desconocido '{record['defect_type']}'.", rel, image_id)
    elif label == "malas" and record["defect_type"] == "sin_determinar":
        report.add("defecto_sin_determinar", "Falta indicar el tipo de defecto.", rel, image_id)
    if record["cap_id"] == config.PENDING_ID:
        report.add("pendiente_asignacion", "Sin cap_id: no se puede agrupar por taparrosca física.", rel, image_id)


def validate_dataset(manager: DatasetManager, check_similar: bool = True) -> ValidationReport:
    """Valida archivos y metadatos del dataset administrado por ``manager``."""
    report = ValidationReport()
    records = manager.records
    report.records_checked = len(records)

    # 1. Consistencia interna de los metadatos.
    seen_ids: set[str] = set()
    for record in records:
        if record["image_id"] in seen_ids:
            report.add("metadato_invalido", "image_id repetido.", record["relative_path"], record["image_id"])
        seen_ids.add(record["image_id"])
        _check_record_fields(record, report)

    # 2. Metadatos que apuntan a archivos inexistentes + análisis de cada archivo.
    registered = set()
    for record in records:
        rel = record["relative_path"]
        registered.add(Path(rel).as_posix().lower())
        path = manager.absolute_path(record)
        if not path.is_file():
            report.add("archivo_inexistente", "El archivo registrado no existe.", rel, record["image_id"])
            continue
        report.files_checked += 1
        metrics = _check_file(path, rel, record["image_id"], record["label"], report)
        if metrics is None:
            continue
        report.metrics.append(metrics)
        if record["sha256"] and record["sha256"] != metrics.sha256:
            report.add("archivo_modificado", "El SHA-256 no coincide con el registrado.", rel, record["image_id"])

    # 3. Archivos en las carpetas de clase sin metadatos.
    for label in config.CLASS_MAPPING:
        folder = manager.dataset_dir / label
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(manager.dataset_dir).as_posix()
            if rel.lower() not in registered:
                report.files_checked += 1
                report.add("sin_metadatos", "Archivo no registrado en images.csv.", rel)
                _check_file(path, rel, "", label, report)

    # 4. Duplicados exactos (SHA-256 real del archivo).
    by_sha: dict[str, list[ImageMetrics]] = defaultdict(list)
    for m in report.metrics:
        by_sha[m.sha256].append(m)
    for group in by_sha.values():
        if len(group) < 2:
            continue
        others = ", ".join(m.relative_path for m in group)
        code = "duplicado_con_etiquetas_distintas" if len({m.label for m in group}) > 1 else "duplicado_exacto"
        for m in group:
            report.add(code, f"Mismo contenido que: {others}", m.relative_path, m.image_id)

    # 5. Una taparrosca física no puede tener ambas etiquetas.
    labels_by_cap: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record["cap_id"] != config.PENDING_ID:
            labels_by_cap[record["cap_id"]].add(record["label"])
    for cap_id, labels in sorted(labels_by_cap.items()):
        if len(labels) > 1:
            for record in records:
                if record["cap_id"] == cap_id:
                    report.add("tapa_con_etiquetas_distintas", f"'{cap_id}' tiene fotos en {sorted(labels)}.",
                               record["relative_path"], record["image_id"])

    # 6. Casi duplicados entre taparroscas distintas (opcional).
    if check_similar:
        cap_of = {r["image_id"]: r["cap_id"] for r in records}
        items = [m for m in report.metrics if m.image_id]
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                if a.sha256 == b.sha256:
                    continue
                same_cap = cap_of[a.image_id] == cap_of[b.image_id] != config.PENDING_ID
                if not same_cap and hamming(a.dhash, b.dhash) <= config.PERCEPTUAL_HASH_MAX_DISTANCE:
                    detail = f"Muy parecida a {b.relative_path} (distancia {hamming(a.dhash, b.dhash)})."
                    report.add("posible_casi_duplicado", detail, a.relative_path, a.image_id)
    return report
