"""Validación del dataset (no modifica ni elimina ninguna imagen).

    python -m scripts.validate_dataset
    python -m scripts.validate_dataset --no-similar     # omite la búsqueda de casi duplicados

Guarda el detalle en reports/dataset/validation.json. Código de salida 1 si
hay errores que impiden usar el dataset; las advertencias no cambian el código.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.dataset_manager import DatasetError, DatasetManager, write_bytes_atomic  # noqa: E402
from software.dataset_validator import ISSUE_CODES, validate_dataset  # noqa: E402


def print_report(report) -> None:
    """Muestra el resumen agrupado por tipo de incidencia."""
    print(f"Registros revisados: {report.records_checked}   Archivos revisados: {report.files_checked}")
    if not report.issues:
        print("Sin incidencias.")
        return
    for code, count in sorted(report.counts_by_code().items(), key=lambda kv: (ISSUE_CODES[kv[0]][0], kv[0])):
        severity, description = ISSUE_CODES[code]
        print(f"[{severity.upper():<11}] {description}: {count}")
        for issue in [i for i in report.issues if i.code == code][:5]:
            print(f"      {issue.relative_path or '-'}: {issue.message}")
        if count > 5:
            print(f"      ... y {count - 5} más (ver validation.json)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida imágenes y metadatos del dataset.")
    parser.add_argument("--no-similar", action="store_true", help="no buscar fotografías casi idénticas")
    args = parser.parse_args(argv)

    manager = DatasetManager()
    try:
        report = validate_dataset(manager, check_similar=not args.no_similar)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 1
    print_report(report)
    output = config.DATASET_REPORTS_DIR / "validation.json"
    write_bytes_atomic(output, json.dumps(report.to_dict(), indent=2, ensure_ascii=False).encode("utf-8"))
    print("-" * 60)
    print(f"Errores: {len(report.errors)}   Advertencias: {len(report.warnings)}")
    print(f"Detalle: {output.relative_to(config.PROJECT_ROOT).as_posix()}")
    return 1 if report.has_errors else 0


if __name__ == "__main__":
    sys.exit(main())
