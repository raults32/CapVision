"""División reproducible del dataset en entrenamiento, validación y prueba.

No se copian imágenes: se generan manifiestos CSV con las rutas de cada conjunto.

Para evitar fuga de datos, la unidad que se reparte NO es la fotografía sino el
**grupo**:
- ``group_by="cap"`` (predeterminado): todas las fotos de una misma taparrosca
  física (``cap_id``) van al mismo conjunto.
- ``group_by="lot"``: todas las fotos de un mismo lote (buenas y malas) van al
  mismo conjunto. Útil si las tapas de un lote comparten características
  (color, fabricante, fecha) que la red podría memorizar.
- Las fotos con contenido idéntico (mismo SHA-256) se fusionan en un solo grupo.

Antes de agrupar se rechazan las contradicciones: una taparrosca o una foto
idéntica registrada como buena y como mala.

Las imágenes sin ``cap_id`` (``pendiente``) se EXCLUYEN por defecto, porque no
se puede verificar a qué taparrosca pertenecen. Con ``include_pending=True``
cada una se trata como un grupo propio y se registra una advertencia.

Agrupando por taparrosca, la división se hace por separado para cada clase
(estratificada), de modo que los tres conjuntos conservan una proporción de
clases parecida. Agrupando por lote se reparten lotes completos y se advierte
si algún conjunto queda sin alguna clase.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from software import config
from software.dataset_manager import write_bytes_atomic

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
# "roi" (x,y,w,h o vacío) permite al pipeline de la CNN recortar la misma región
# usada al capturar. Manifiestos antiguos sin esta columna siguen siendo válidos.
SPLIT_FIELDS = ["image_id", "relative_path", "label", "class_id", "cap_id", "lot_id", "group_id", "roi"]


class SplitError(RuntimeError):
    """La división no puede hacerse de forma confiable."""


@dataclass
class SplitResult:
    assignments: dict[str, list[dict]]
    summary: dict
    warnings: list[str] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)


class _UnionFind:
    """Une grupos que comparten fotos idénticas."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(
    records: list[dict], group_by: str = "cap", include_pending: bool = False
) -> tuple[dict[str, list[dict]], list[dict], list[str]]:
    """Agrupa los registros. Devuelve ``(grupos, excluidos, advertencias)``."""
    if group_by not in ("cap", "lot"):
        raise ValueError("group_by debe ser 'cap' o 'lot'.")
    pending = config.PENDING_ID
    warnings: list[str] = []
    excluded: list[dict] = []
    keyed: list[tuple[str, dict]] = []
    fallback_to_cap = 0

    for record in records:
        if group_by == "lot" and record["lot_id"] != pending:
            key = f"lote:{record['lot_id']}"
        elif record["cap_id"] != pending:
            key = f"tapa:{record['cap_id']}"
            fallback_to_cap += group_by == "lot"
        elif include_pending:
            key = f"imagen:{record['image_id']}"
        else:
            excluded.append({**record, "exclusion_reason": "sin cap_id (pertenencia física no verificable)"})
            continue
        keyed.append((key, record))

    pending_included = sum(1 for k, _ in keyed if k.startswith("imagen:"))
    if excluded:
        warnings.append(f"{len(excluded)} imagen(es) sin cap_id quedaron EXCLUIDAS de la división.")
    if pending_included:
        warnings.append(
            f"{pending_included} imagen(es) sin cap_id se trataron como taparroscas independientes; "
            "si varias son de la misma tapa puede haber fuga de datos."
        )
    if fallback_to_cap:
        warnings.append(f"{fallback_to_cap} imagen(es) sin lot_id se agruparon por cap_id.")

    # Fusionar grupos que contienen la misma fotografía.
    uf = _UnionFind()
    first_key_by_sha: dict[str, str] = {}
    for key, record in keyed:
        uf.find(key)
        sha = record.get("sha256", "")
        if sha:
            if sha in first_key_by_sha and uf.find(first_key_by_sha[sha]) != uf.find(key):
                warnings.append(f"Duplicado exacto entre {first_key_by_sha[sha]} y {key}: se unieron en un grupo.")
                uf.union(first_key_by_sha[sha], key)
            first_key_by_sha.setdefault(sha, key)

    groups: dict[str, list[dict]] = defaultdict(list)
    for key, record in keyed:
        groups[uf.find(key)].append(record)
    return dict(groups), excluded, warnings


def label_conflicts(records: list[dict]) -> list[str]:
    """Taparroscas o fotografías idénticas registradas como buenas y malas a la vez."""
    by_cap: dict[str, set[str]] = defaultdict(set)
    by_sha: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record["cap_id"] != config.PENDING_ID:
            by_cap[record["cap_id"]].add(record["label"])
        if record.get("sha256"):
            by_sha[record["sha256"]].add(record["label"])
    problems = [f"taparrosca '{cap}' con fotos buenas y malas" for cap, labels in sorted(by_cap.items()) if len(labels) > 1]
    problems += [f"foto idéntica (SHA {sha[:12]}…) como buena y mala" for sha, labels in sorted(by_sha.items()) if len(labels) > 1]
    return problems


def _assign_class(group_ids: list[str], sizes: dict[str, int], ratios: dict[str, float]) -> dict[str, str]:
    """Reparte grupos de una clase: uno por conjunto y luego al de mayor déficit."""
    total = sum(sizes[g] for g in group_ids)
    target = {name: ratios[name] * total for name in SPLIT_NAMES}
    current = {name: 0 for name in SPLIT_NAMES}
    result: dict[str, str] = {}
    order = ("test", "validation", "train")  # garantiza al menos un grupo en cada conjunto
    for name, gid in zip(order, group_ids):
        result[gid] = name
        current[name] += sizes[gid]
    for gid in group_ids[len(order):]:
        name = max(SPLIT_NAMES, key=lambda n: (target[n] - current[n]) / target[n] if target[n] else -1)
        result[gid] = name
        current[name] += sizes[gid]
    return result


# =============================================================================
# DIVISIÓN DEL DATASET: train (70%) / validation (15%) / test (15%)
# Resultado actual: 182 / 41 / 40 fotos -> dataset/splits/*.csv
# Se reparte por tapa física, para que la misma tapa no quede en dos conjuntos.
# =============================================================================
def split_records(
    records: list[dict],
    ratios: dict[str, float] | None = None,
    seed: int = config.RANDOM_SEED,
    group_by: str = "cap",
    include_pending: bool = False,
    min_groups: int = config.SPLIT_MIN_GROUPS_PER_CLASS,
    recommended_groups: int = config.SPLIT_RECOMMENDED_GROUPS_PER_CLASS,
) -> SplitResult:
    """Divide los registros sin fuga de datos entre conjuntos.

    Raises:
        SplitError: si no hay imágenes, si un grupo mezcla etiquetas o si alguna
            clase tiene menos de ``min_groups`` grupos independientes.
    """
    ratios = dict(ratios or config.SPLIT_RATIOS)
    if set(ratios) != set(SPLIT_NAMES) or any(v <= 0 for v in ratios.values()) or abs(sum(ratios.values()) - 1) > 1e-6:
        raise ValueError("Las proporciones deben ser positivas para train/validation/test y sumar 1.")
    if not records:
        raise SplitError("El dataset está vacío: no hay imágenes que dividir.")

    conflicts = label_conflicts(records)
    if conflicts:
        raise SplitError("Etiquetas contradictorias (corríjalas antes de dividir): " + "; ".join(conflicts))

    groups, excluded, warnings = build_groups(records, group_by, include_pending)
    rng = random.Random(seed)
    sizes = {gid: len(items) for gid, items in groups.items()}
    group_split: dict[str, str] = {}

    def check_count(ids: list[str], what: str) -> None:
        if len(ids) < min_groups:
            raise SplitError(
                f"{what} tiene {len(ids)} grupo(s) independiente(s) ({group_by}); se necesitan al menos "
                f"{min_groups} para una división confiable. Capture más taparroscas físicas distintas o asigne "
                "cap_id/lot_id a las imágenes pendientes."
            )
        if len(ids) < recommended_groups:
            warnings.append(
                f"{what} solo tiene {len(ids)} grupos; se recomiendan al menos {recommended_groups}. "
                "Las métricas de validación y prueba serán poco estables."
            )

    if group_by == "cap":
        # Cada grupo (taparrosca) tiene una sola etiqueta: se divide por clase (estratificado).
        for label in config.CLASS_MAPPING:
            ids = sorted(gid for gid, items in groups.items() if items[0]["label"] == label)
            check_count(ids, f"La clase '{label}'")
            rng.shuffle(ids)
            group_split.update(_assign_class(ids, sizes, ratios))
    else:
        # Un lote puede contener tapas buenas y malas: se reparten lotes completos.
        ids = sorted(groups)
        check_count(ids, "El dataset")
        rng.shuffle(ids)
        group_split.update(_assign_class(ids, sizes, ratios))

    assignments: dict[str, list[dict]] = {name: [] for name in SPLIT_NAMES}
    for gid in sorted(groups):
        for record in sorted(groups[gid], key=lambda r: r["image_id"]):
            assignments[group_split[gid]].append({
                "image_id": record["image_id"],
                "relative_path": record["relative_path"],
                "label": record["label"],
                "class_id": str(config.CLASS_MAPPING[record["label"]]),
                "cap_id": record["cap_id"],
                "lot_id": record["lot_id"],
                "group_id": gid,
                "roi": record.get("roi", ""),
            })

    problems = check_leakage(assignments, records)
    if problems:  # no debería ocurrir; es una comprobación de seguridad
        raise SplitError("Se detectó fuga de datos: " + "; ".join(problems))
    for name, rows in assignments.items():
        for label in config.CLASS_MAPPING:
            if not any(r["label"] == label for r in rows):
                warnings.append(f"El conjunto '{name}' no contiene imágenes de la clase '{label}'.")

    total = sum(len(rows) for rows in assignments.values())
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "group_by": group_by,
        "include_pending": include_pending,
        "requested_ratios": ratios,
        "class_mapping": dict(config.CLASS_MAPPING),
        "total_images_split": total,
        "excluded_images": len(excluded),
        "splits": {
            name: {
                "images": len(rows),
                "percent": round(100 * len(rows) / total, 2) if total else 0.0,
                "groups": len({r["group_id"] for r in rows}),
                "by_label": {label: sum(1 for r in rows if r["label"] == label) for label in config.CLASS_MAPPING},
            }
            for name, rows in assignments.items()
        },
        "warnings": warnings,
    }
    return SplitResult(assignments, summary, warnings, excluded)


def check_leakage(assignments: dict[str, list[dict]], records: list[dict] | None = None) -> list[str]:
    """Detecta imágenes, grupos, taparroscas o contenidos repetidos entre conjuntos."""
    problems = []
    sha_of = {r["image_id"]: r.get("sha256", "") for r in (records or [])}
    for key, name in (("image_id", "imagen"), ("group_id", "grupo"), ("cap_id", "taparrosca")):
        owner: dict[str, str] = {}
        for split, rows in assignments.items():
            for row in rows:
                value = row[key]
                if key == "cap_id" and value == config.PENDING_ID:
                    continue
                if value in owner and owner[value] != split:
                    problems.append(f"{name} '{value}' en {owner[value]} y {split}")
                owner.setdefault(value, split)
    owner_sha: dict[str, str] = {}
    for split, rows in assignments.items():
        for row in rows:
            sha = sha_of.get(row["image_id"], "")
            if sha and sha in owner_sha and owner_sha[sha] != split:
                problems.append(f"contenido duplicado en {owner_sha[sha]} y {split}")
            if sha:
                owner_sha.setdefault(sha, split)
    return problems


def write_split(result: SplitResult, splits_dir: Path, metadata_csv: Path | None = None) -> list[Path]:
    """Escribe ``train.csv``, ``validation.csv``, ``test.csv`` y ``split_config.json``."""
    splits_dir = Path(splits_dir)
    written = []
    for name, rows in result.assignments.items():
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=SPLIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = splits_dir / f"{name}.csv"
        write_bytes_atomic(path, buffer.getvalue().encode("utf-8"))
        written.append(path)

    summary = dict(result.summary)
    if metadata_csv is not None and Path(metadata_csv).exists():
        # Permite detectar si los metadatos cambiaron después de dividir.
        summary["metadata_sha256"] = hashlib.sha256(Path(metadata_csv).read_bytes()).hexdigest()
    summary["excluded"] = [
        {"image_id": r["image_id"], "relative_path": r["relative_path"], "reason": r["exclusion_reason"]}
        for r in result.excluded
    ]
    path = splits_dir / "split_config.json"
    write_bytes_atomic(path, json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8"))
    written.append(path)
    return written


def load_split(splits_dir: Path) -> dict | None:
    """Lee una división existente (``None`` si no se ha generado)."""
    splits_dir = Path(splits_dir)
    config_path = splits_dir / "split_config.json"
    if not config_path.exists():
        return None
    data = {"config": json.loads(config_path.read_text(encoding="utf-8")), "splits": {}}
    for name in SPLIT_NAMES:
        path = splits_dir / f"{name}.csv"
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))) if path.exists() else []
        data["splits"][name] = rows
    return data
