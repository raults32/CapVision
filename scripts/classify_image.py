"""Clasifica una fotografía individual de una taparrosca (Fase 7).

    python -m scripts.classify_image --image "C:\\Fotos\\tapa 001.jpg"
    python -m scripts.classify_image --image foto.jpg --model "models/modelo_taparroscas.keras"
    python -m scripts.classify_image --select            # cuadro de diálogo de Windows
    python -m scripts.classify_image --image foto.jpg --show --json

Códigos de salida: 0 = predicción válida (aprobada, no aprobada o en revisión);
1 = imagen inválida, modelo no disponible o error; 0 también si se cancela el
selector. La imagen original nunca se modifica.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from software import config
from software.image_processing import parse_roi

FILE_TYPES = [("Imágenes", " ".join(f"*{e}" for e in config.IMAGE_EXTENSIONS))] + \
             [(e[1:].upper(), f"*{e}") for e in config.IMAGE_EXTENSIONS]


def select_image_file() -> Path | None:
    """Abre el diálogo nativo para elegir una imagen; ``None`` si se cancela."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askopenfilename(title="Seleccione la fotografía de la taparrosca", filetypes=FILE_TYPES)
    finally:
        root.destroy()
    return Path(chosen) if chosen else None


def format_result(result, model_path: str) -> str:
    """Texto legible para la terminal."""
    def fmt(value, pattern="{:.4f}"):
        return "—" if value is None else pattern.format(value)

    lines = [
        f"Imagen:            {result.image_path}",
        f"Modelo:            {model_path} (versión: {result.model_version or '—'})",
        f"Estado:            {result.status}",
    ]
    if result.is_prediction:
        lines += [
            f"Categoría predicha: {result.predicted_class} = {result.class_name}",
            f"Score buena:       {fmt(result.score_good)}",
            f"Score mala:        {fmt(result.score_bad)}  (1 - score buena)",
            f"Umbral:            {fmt(result.threshold)}",
            f"Resultado:         {'TRUE (aprobada)' if result.approved else 'FALSE (no aprobada)'}",
            f"Inferencia:        {fmt(result.inference_time_ms, '{:.1f}')} ms | preprocesamiento "
            f"{fmt(result.preprocessing_time_ms, '{:.1f}')} ms | total {fmt(result.total_processing_time_ms, '{:.1f}')} ms",
        ]
        if result.image_width:
            lines.append(f"Resolución:        {result.image_width}x{result.image_height}")
    else:
        lines += [
            "Resultado:         FALSE (no aprobada por problema operativo; NO es un defecto confirmado)",
            f"Motivo:            {result.error_message}",
        ]
    for warning in result.warnings:
        lines.append(f"Advertencia:       {warning}")
    if result.is_prediction:
        lines.append("Nota: el score es la salida sigmoide de la red, no una probabilidad calibrada.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clasifica una fotografía de taparrosca con el modelo entrenado.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Ruta de la imagen (use comillas si tiene espacios).")
    source.add_argument("--select", action="store_true", help="Elegir la imagen con un cuadro de diálogo.")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="Archivo .keras del modelo.")
    parser.add_argument("--roi", default="", help="Región 'x,y,ancho,alto' a recortar (opcional).")
    parser.add_argument("--review-margin", type=float, default=None,
                        help="Zona de incertidumbre alrededor del umbral (solo si la validación la justifica).")
    parser.add_argument("--show", action="store_true", help="Mostrar la imagen con el resultado (OpenCV).")
    parser.add_argument("--json", action="store_true", help="Imprimir el resultado estructurado en JSON.")
    parser.add_argument("--no-log", action="store_true", help="No registrar en reports/predictions/.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        roi = parse_roi(args.roi)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.review_margin is not None and not 0.0 < args.review_margin < 0.5:
        print("ERROR: --review-margin debe estar en (0, 0.5).", file=sys.stderr)
        return 1

    if args.select:
        image_path = select_image_file()
        if image_path is None:
            print("Selección cancelada: no se clasificó ninguna imagen.")
            return 0
    else:
        image_path = Path(args.image)

    # Importación diferida: TensorFlow solo se carga si hay algo que clasificar.
    from software.prediction_logger import PredictionLogError, PredictionLogger
    from software.predict import TaparroscaClassifier

    classifier = TaparroscaClassifier(args.model, review_margin=args.review_margin)
    result = classifier.predict_image(image_path, roi=roi)

    if args.json:
        print(result.to_json())
    else:
        print(format_result(result, args.model))
        if result.status == config.STATUS_MODEL_UNAVAILABLE:
            print("\nCLASIFICACIÓN REAL PENDIENTE: no hay un modelo entrenado y promovido disponible.")

    if not args.no_log:
        try:
            PredictionLogger(directory=config.PREDICTIONS_DIR).log(result)
        except PredictionLogError as exc:
            print(f"Advertencia: {exc}", file=sys.stderr)

    if args.show:
        from software.dataset_manager import read_image
        from software.result_overlay import show_result

        image = read_image(image_path) if image_path.is_file() else None
        if image is None:
            print("No se puede mostrar: la imagen no pudo leerse.", file=sys.stderr)
        else:
            show_result(image, result, title=f"Taparrosca - {image_path.name}")

    return 0 if result.is_prediction else 1


if __name__ == "__main__":
    raise SystemExit(main())
