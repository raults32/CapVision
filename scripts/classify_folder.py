"""Clasifica las fotografías de una carpeta, una por una (Fase 7).

    python -m scripts.classify_folder --source "C:\\Fotos\\Taparroscas"
    python -m scripts.classify_folder --select --recursive
    python -m scripts.classify_folder --source fotos --output-dir reports/predictions/lote_01

- El modelo se carga una sola vez.
- Un archivo inválido no detiene el lote: queda registrado con su motivo.
- Las fotografías NO se mueven, renombran ni eliminan.
- Se exportan ``results.csv`` y ``results.json`` en la carpeta de salida.

IMPORTANTE: las imágenes no tienen etiqueta real, así que el resumen cuenta
decisiones (aprobadas / no aprobadas), NO mide exactitud. Para medir el
desempeño se usa ``python -m software.evaluate`` con el conjunto de prueba.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from software import config


def find_images(source: Path, recursive: bool = False) -> tuple[list[Path], list[Path]]:
    """Devuelve ``(imágenes compatibles, otros archivos)`` en orden alfabético."""
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in Path(source).glob(pattern) if p.is_file())
    images = [p for p in files if p.suffix.lower() in config.IMAGE_EXTENSIONS]
    others = [p for p in files if p.suffix.lower() not in config.IMAGE_EXTENSIONS]
    return images, others


def summarize(results: list, skipped: int = 0) -> dict:
    """Conteos por estado y tiempos. No es una métrica de exactitud."""
    counts = Counter(r.status for r in results)
    times = [r.inference_time_ms for r in results if r.inference_time_ms is not None]
    totals = [r.total_processing_time_ms for r in results if r.is_prediction and r.total_processing_time_ms is not None]
    return {
        "images": len(results),
        "skipped_non_image_files": skipped,
        "approved": counts.get(config.STATUS_APPROVED, 0),
        "rejected": counts.get(config.STATUS_REJECTED, 0),
        "review": counts.get(config.STATUS_REVIEW, 0),
        "invalid_images": counts.get(config.STATUS_INVALID_IMAGE, 0),
        "model_unavailable": counts.get(config.STATUS_MODEL_UNAVAILABLE, 0),
        "inference_errors": counts.get(config.STATUS_INFERENCE_ERROR, 0),
        "mean_inference_ms": statistics.fmean(times) if times else None,
        "mean_total_ms": statistics.fmean(totals) if totals else None,
        "note": "Imágenes sin etiqueta real: los conteos son decisiones del modelo, no una medida de exactitud.",
    }


def classify_folder(source: Path, classifier, recursive: bool = False, logger=None, progress=None) -> tuple[list, dict]:
    """Clasifica todas las imágenes de ``source`` con un clasificador ya creado."""
    images, others = find_images(source, recursive)
    results = []
    for i, path in enumerate(images, 1):
        result = classifier.predict_image(path)
        results.append(result)
        if logger is not None:
            logger.log(result)
        if progress:
            progress(i, len(images), path, result)
        if result.status == config.STATUS_MODEL_UNAVAILABLE:
            break   # sin modelo, ninguna otra imagen podrá clasificarse
    return results, summarize(results, skipped=len(others))


def print_summary(summary: dict, out_dir: Path | None) -> None:
    print("\nRESUMEN DEL LOTE")
    print(f"  Imágenes procesadas:   {summary['images']}  (otros archivos omitidos: {summary['skipped_non_image_files']})")
    print(f"  Aprobadas (TRUE):      {summary['approved']}")
    print(f"  No aprobadas (FALSE):  {summary['rejected']}")
    print(f"  Requieren revisión:    {summary['review']}")
    print(f"  Imágenes inválidas:    {summary['invalid_images']}  (no son defectos confirmados)")
    print(f"  Errores de inferencia: {summary['inference_errors']}")
    if summary["model_unavailable"]:
        print("  MODELO NO DISPONIBLE: CLASIFICACIÓN REAL PENDIENTE.")
    if summary["mean_inference_ms"] is not None:
        print(f"  Inferencia media:      {summary['mean_inference_ms']:.1f} ms (total medio {summary['mean_total_ms']:.1f} ms)")
    print(f"  Nota: {summary['note']}")
    if out_dir:
        print(f"  Resultados: {out_dir}")


def select_folder() -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askdirectory(title="Seleccione la carpeta de fotografías")
    finally:
        root.destroy()
    return Path(chosen) if chosen else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clasifica todas las fotografías de una carpeta.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="Carpeta con fotografías.")
    src.add_argument("--select", action="store_true", help="Elegir la carpeta con un cuadro de diálogo.")
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    parser.add_argument("--recursive", action="store_true", help="Incluir subcarpetas.")
    parser.add_argument("--output-dir", default=None,
                        help="Carpeta para results.csv y results.json (por defecto reports/predictions/lote_<fecha>).")
    parser.add_argument("--review-margin", type=float, default=None)
    parser.add_argument("--no-log", action="store_true", help="No agregar al historial predictions.csv/jsonl.")
    args = parser.parse_args(argv)

    source = select_folder() if args.select else Path(args.source)
    if source is None:
        print("Selección cancelada: no se clasificó ninguna carpeta.")
        return 0
    if not source.is_dir():
        print(f"ERROR: no existe la carpeta {source}", file=sys.stderr)
        return 1

    from software.prediction_logger import (PredictionLogError, PredictionLogger, write_results_csv,
                                            write_results_json)
    from software.predict import TaparroscaClassifier

    classifier = TaparroscaClassifier(args.model, review_margin=args.review_margin)
    logger = None if args.no_log else PredictionLogger(directory=config.PREDICTIONS_DIR)

    def progress(i, n, path, result):
        score = "" if result.score_good is None else f" score={result.score_good:.3f}"
        print(f"[{i}/{n}] {path.name}: {result.status}{score}")

    try:
        results, summary = classify_folder(source, classifier, args.recursive, logger, progress)
    except PredictionLogError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not results:
        print(f"No se encontraron imágenes compatibles ({', '.join(config.IMAGE_EXTENSIONS)}) en {source}.")
        return 0

    out_dir = Path(args.output_dir) if args.output_dir else \
        config.PREDICTIONS_DIR / f"lote_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    summary["source"] = str(source)
    summary["model"] = args.model
    try:
        write_results_csv(results, out_dir / "results.csv")
        write_results_json(results, out_dir / "results.json", summary)
    except PredictionLogError as exc:
        print(f"ERROR al exportar: {exc}", file=sys.stderr)
        out_dir = None
    print_summary(summary, out_dir)
    return 0 if summary["model_unavailable"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
