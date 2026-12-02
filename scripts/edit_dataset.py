"""Corrección segura de etiquetas y metadatos del dataset.

Todas las operaciones pasan por DatasetManager, que mueve los archivos y
actualiza images.csv a la vez (y revierte si algo falla).

Ejemplos:

    python -m scripts.edit_dataset list --pending
    python -m scripts.edit_dataset relabel --image img_3f9a1c2b4d5e --label malas --defect grieta
    python -m scripts.edit_dataset relabel --cap tapa_0007 --label buenas
    python -m scripts.edit_dataset assign --image img_3f9a1c2b4d5e img_8e7d6c5b4a39 --cap tapa_0012 --lot lote_02
    python -m scripts.edit_dataset assign --file "buenas_20261201_2215*" --cap tapa_0013
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.dataset_manager import DatasetError, DatasetManager  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrige etiquetas y metadatos del dataset.")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="mostrar imágenes registradas")
    listing.add_argument("--pending", action="store_true", help="solo las que no tienen cap_id")
    listing.add_argument("--label", choices=list(config.CLASS_MAPPING))

    relabel = sub.add_parser("relabel", help="cambiar la etiqueta (mueve el archivo de carpeta)")
    target = relabel.add_mutually_exclusive_group(required=True)
    target.add_argument("--image", help="image_id de una imagen")
    target.add_argument("--cap", help="cap_id: cambia todas las fotos de esa taparrosca")
    relabel.add_argument("--label", required=True, choices=list(config.CLASS_MAPPING))
    relabel.add_argument("--defect", choices=list(config.DEFECT_TYPES))

    assign = sub.add_parser("assign", help="asignar cap_id, lote, defecto o notas")
    who = assign.add_mutually_exclusive_group(required=True)
    who.add_argument("--image", nargs="+", help="uno o varios image_id")
    who.add_argument("--file", help="patrón de nombre de archivo, p. ej. 'buenas_20261201_*'")
    assign.add_argument("--cap")
    assign.add_argument("--lot")
    assign.add_argument("--defect", choices=list(config.DEFECT_TYPES))
    assign.add_argument("--notes")
    return parser.parse_args(argv)


def cmd_list(manager: DatasetManager, args: argparse.Namespace) -> int:
    rows = [r for r in manager.records
            if (not args.pending or r["cap_id"] == config.PENDING_ID) and (not args.label or r["label"] == args.label)]
    for r in rows:
        print(f"{r['image_id']}  {r['label']:<6}  {r['cap_id']:<12} {r['lot_id']:<12} {r['defect_type']:<20} {r['relative_path']}")
    print(f"{len(rows)} imagen(es).")
    return 0


def cmd_relabel(manager: DatasetManager, args: argparse.Namespace) -> int:
    if args.image:
        records = [manager.relabel(args.image, args.label, args.defect)]
    else:
        records = manager.relabel_cap(args.cap, args.label, args.defect)
    for r in records:
        print(f"Ahora '{r['label']}': {r['relative_path']}")
    print(f"{len(records)} imagen(es) actualizada(s).")
    return 0


def cmd_assign(manager: DatasetManager, args: argparse.Namespace) -> int:
    if args.image:
        ids = args.image
    else:
        ids = [r["image_id"] for r in manager.records if fnmatch.fnmatch(r["filename"], args.file)]
    if not ids:
        print("Ninguna imagen coincide.")
        return 1
    if all(v is None for v in (args.cap, args.lot, args.defect, args.notes)):
        print("Indique al menos --cap, --lot, --defect o --notes.")
        return 2
    for image_id in ids:
        r = manager.update_record(image_id, cap_id=args.cap, lot_id=args.lot, defect_type=args.defect, notes=args.notes)
        print(f"{r['image_id']}: cap={r['cap_id']} lote={r['lot_id']} defecto={r['defect_type']}")
    print(f"{len(ids)} imagen(es) actualizada(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manager = DatasetManager()
    commands = {"list": cmd_list, "relabel": cmd_relabel, "assign": cmd_assign}
    try:
        return commands[args.command](manager, args)
    except (DatasetError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
