"""División reproducible del dataset (70/15/15) sin fuga de datos.

    python -m scripts.split_dataset
    python -m scripts.split_dataset --seed 42 --group-by lot
    python -m scripts.split_dataset --include-pending     # NO recomendado (ver docs/dataset.md)

Antes de dividir se valida el dataset; si hay errores (archivos dañados,
etiquetas contradictorias, metadatos desincronizados) la división se cancela.
Si no hay suficientes taparroscas físicas distintas, se informa del problema
y NO se genera una división.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.dataset_manager import DatasetError, DatasetManager  # noqa: E402
from software.dataset_split import SplitError, split_records, write_split  # noqa: E402
from software.dataset_validator import validate_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Divide el dataset en train/validation/test.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--group-by", choices=("cap", "lot"), default="cap",
                        help="unidad que no puede repartirse entre conjuntos")
    parser.add_argument("--include-pending", action="store_true",
                        help="incluir imágenes sin cap_id como tapas independientes (riesgo de fuga)")
    args = parser.parse_args(argv)

    manager = DatasetManager()
    try:
        report = validate_dataset(manager, check_similar=False)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 1
    if report.has_errors:
        print(f"La validación encontró {len(report.errors)} error(es). Ejecute 'python -m scripts.validate_dataset', "
              "corríjalos y vuelva a intentarlo. No se generó ninguna división.")
        return 1
    duplicates = len(report.paths_with("duplicado_exacto"))
    if duplicates:
        print(f"AVISO: {duplicates} imagen(es) con duplicados exactos; se mantendrán en el mismo conjunto.")

    try:
        result = split_records(manager.records, seed=args.seed, group_by=args.group_by,
                               include_pending=args.include_pending)
    except SplitError as exc:
        print(f"No se generó la división: {exc}")
        return 1

    paths = write_split(result, manager.splits_dir, manager.metadata_csv)
    print(f"División generada (semilla {args.seed}, agrupada por {args.group_by}):")
    for name, data in result.summary["splits"].items():
        by_label = ", ".join(f"{k}: {v}" for k, v in data["by_label"].items())
        print(f"  {name:<10} {data['images']:>5} imágenes ({data['percent']:5.1f} %)  {data['groups']} grupos  [{by_label}]")
    for warning in result.warnings:
        print(f"AVISO: {warning}")
    print("Archivos: " + ", ".join(p.relative_to(config.PROJECT_ROOT).as_posix() for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
