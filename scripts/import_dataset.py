"""Importación de fotografías existentes al dataset.

Ejemplos (desde la raíz del proyecto, con el entorno virtual activo):

    python -m scripts.import_dataset --source "C:\\Fotos\\Buenas" --label buenas --dry-run
    python -m scripts.import_dataset --source "C:\\Fotos\\Buenas" --label buenas
    python -m scripts.import_dataset --source "C:\\Fotos\\Malas" --label malas --recursive
    python -m scripts.import_dataset --source "C:\\Fotos\\Tapa7" --label malas --cap tapa_0007 --defect grieta

Las imágenes se COPIAN (los originales no se modifican ni eliminan). Sin --cap
y --lot quedan como 'pendiente': no se asume que cada foto sea una taparrosca
distinta. Esas imágenes no entran en la división hasta asignarles un cap_id
(ver scripts/edit_dataset.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.dataset_manager import (  # noqa: E402
    STATUS_ACCEPTED,
    STATUS_REJECTED,
    STATUS_SKIPPED,
    DatasetError,
    DatasetManager,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Importa fotografías existentes al dataset.")
    parser.add_argument("--source", required=True, type=Path, help="carpeta con las fotografías")
    parser.add_argument("--label", required=True, choices=list(config.CLASS_MAPPING), help="buenas o malas")
    parser.add_argument("--recursive", action="store_true", help="incluir subcarpetas")
    parser.add_argument("--dry-run", action="store_true", help="simular sin copiar nada")
    parser.add_argument("--cap", default=config.PENDING_ID, help="cap_id para TODAS las fotos (solo si son de una misma tapa)")
    parser.add_argument("--lot", default=config.PENDING_ID, help="lot_id para todas las fotos")
    parser.add_argument("--defect", choices=list(config.DEFECT_TYPES), default=None, help="tipo de defecto")
    parser.add_argument("--notes", default="", help="nota para todas las fotos")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manager = DatasetManager()
    try:
        if not args.dry_run:
            manager.ensure_structure()
        summary = manager.import_folder(
            args.source, args.label, recursive=args.recursive, dry_run=args.dry_run,
            cap_id=args.cap, lot_id=args.lot, defect_type=args.defect, notes=args.notes,
        )
    except (DatasetError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    titulo = "SIMULACIÓN (no se copió nada)" if args.dry_run else "Importación"
    print(f"{titulo}: {args.source} -> dataset/{args.label}")
    for result in summary.results:
        marca = {STATUS_ACCEPTED: "OK      ", STATUS_SKIPPED: "OMITIDA ", STATUS_REJECTED: "RECHAZADA"}[result.status]
        destino = f" -> {result.record['relative_path']}" if result.record else ""
        detalle = f" ({result.reason})" if result.reason else ""
        print(f"  [{marca}] {result.source.name}{destino}{detalle}")
    print("-" * 60)
    print(f"Aceptadas: {summary.accepted}   Omitidas: {summary.skipped}   Rechazadas: {summary.rejected}")
    if summary.accepted and args.cap == config.PENDING_ID:
        verbo = "quedarían" if args.dry_run else "quedaron"
        print(f"AVISO: las imágenes {verbo} sin cap_id ('pendiente'). Asígnelo con scripts/edit_dataset.py "
              "para poder incluirlas en la división.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
