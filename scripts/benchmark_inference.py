"""Mide el tiempo real de inferencia en esta computadora (Fase 7).

    python -m scripts.benchmark_inference --image "C:\\Fotos\\tapa.jpg"
    python -m scripts.benchmark_inference --repetitions 200
    python -m scripts.benchmark_inference --untrained-architecture   # sin modelo entrenado

Mide con ``time.perf_counter()``:
- carga del modelo (lectura y verificación de metadatos + ``keras.models.load_model``);
- primera inferencia (incluye la inicialización perezosa de TensorFlow);
- tras un calentamiento, ``N`` repeticiones de decodificación (si hay archivo),
  preprocesamiento, inferencia y total por imagen: media, mediana, p95, mínimo y máximo.

``--untrained-architecture`` guarda en una carpeta temporal la arquitectura de
la Fase 5 SIN entrenar y la mide. El costo de cómputo es el mismo que el de la
red entrenada (mismas operaciones), pero los scores no significan nada y no se
muestran. Sin ``--image`` se usa una matriz aleatoria del tamaño de la cámara:
el tiempo de la red no depende del contenido de la imagen.

El resultado es la capacidad de CÓMPUTO de esta máquina. No es el rendimiento
de una línea de producción (faltan captura, transporte, sincronización y
actuadores).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from software import config


def cpu_name() -> str:
    """Nombre comercial del procesador (registro de Windows) o el de ``platform``."""
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)), "min_ms": float(arr.min()), "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def build_untrained_model(folder: Path) -> Path:
    """Guarda la arquitectura de la Fase 5 sin entrenar (solo para medir cómputo)."""
    from software import model as cnn

    model = cnn.create_model()
    path = folder / "arquitectura_sin_entrenar.keras"
    cnn.save_model(model, path, trained=False)
    meta = cnn.build_metadata(model, [cnn.STATE_BUILT, cnn.STATE_COMPILED], model_file=path.name)
    cnn.write_metadata(meta, folder / "metadata.json")
    return path


def run_benchmark(model_path: Path, image_path: Path | None = None, repetitions: int = config.BENCHMARK_REPETITIONS,
                  warmup: int = config.BENCHMARK_WARMUP, allow_untrained: bool = False) -> dict:
    """Ejecuta las mediciones y devuelve un diccionario serializable."""
    from software import experiment_manager as em
    from software.dataset_manager import read_image
    from software.model_loader import ModelLoader, clear_cache
    from software.predict import TaparroscaClassifier, read_image_file, validate_array

    if repetitions < 2 or warmup < 0:
        raise ValueError("Se necesitan al menos 2 repeticiones y un calentamiento no negativo.")

    clear_cache()
    t0 = time.perf_counter()
    loader = ModelLoader(model_path, allow_untrained=allow_untrained, use_cache=False)
    loaded = loader.load()
    load_ms = (time.perf_counter() - t0) * 1000.0
    info = loaded.info

    classifier = TaparroscaClassifier(model_path, allow_untrained=allow_untrained, check_quality=False)
    classifier.loader = loader          # reutiliza el modelo ya cargado (no se vuelve a leer)

    if image_path is not None:
        image = read_image_file(image_path)
        source = {"type": "archivo", "name": Path(image_path).name}
    else:
        rng = np.random.default_rng(config.RANDOM_SEED)
        image = rng.integers(0, 256, (config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8)
        source = {"type": "matriz aleatoria (el tiempo de la red no depende del contenido)"}
    validate_array(image)
    source.update(width=int(image.shape[1]), height=int(image.shape[0]))

    t = time.perf_counter()
    classifier.predict_score(classifier.prepare_input(image))
    first_ms = (time.perf_counter() - t) * 1000.0

    for _ in range(warmup):
        classifier.predict_score(classifier.prepare_input(image))

    decode, pre, inf, total = [], [], [], []
    for _ in range(repetitions):
        t_start = time.perf_counter()
        img = read_image(image_path) if image_path is not None else image
        t_dec = time.perf_counter()
        batch = classifier.prepare_input(img)
        t_pre = time.perf_counter()
        score = classifier.predict_score(batch)
        t_inf = time.perf_counter()
        _ = score >= info.threshold                      # interpretación (despreciable)
        t_end = time.perf_counter()
        decode.append((t_dec - t_start) * 1000.0)
        pre.append((t_pre - t_dec) * 1000.0)
        inf.append((t_inf - t_pre) * 1000.0)
        total.append((t_end - t_start) * 1000.0)

    total_stats = stats(total)
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model_path": str(model_path),
        "model_version": info.model_version,
        "model_trained": info.trained,
        "input_resolution": f"{info.input_height}x{info.input_width}x{info.input_channels}",
        "processor": cpu_name(),
        "device": em.device_info()["device"],
        "environment": em.environment_versions(),
        "source_image": source,
        "repetitions": repetitions,
        "warmup": warmup,
        "model_load_ms": load_ms,
        "first_inference_ms": first_ms,
        "decode_ms": stats(decode) if image_path is not None else None,
        "preprocessing_ms": stats(pre),
        "inference_ms": stats(inf),
        "total_per_image_ms": total_stats,
        "theoretical_images_per_second": 1000.0 / total_stats["mean_ms"],
        "note": ("Capacidad de cómputo medida en esta máquina, una imagen a la vez. No incluye cámara, "
                 "transporte ni actuadores: no es el rendimiento de una línea de producción."
                 + ("" if info.trained else " Modelo SIN ENTRENAR: solo costo de cómputo.")),
    }


def print_report(r: dict) -> None:
    print("BENCHMARK DE INFERENCIA")
    print(f"  Modelo:       {r['model_path']} ({r['model_version']}){'' if r['model_trained'] else '  [SIN ENTRENAR]'}")
    print(f"  Procesador:   {r['processor']} | dispositivo {r['device']}")
    print(f"  Entrada red:  {r['input_resolution']} | imagen {r['source_image']['width']}x{r['source_image']['height']}"
          f" ({r['source_image']['type']})")
    print(f"  Repeticiones: {r['repetitions']} (calentamiento {r['warmup']})")
    print(f"  Carga del modelo:    {r['model_load_ms']:.1f} ms")
    print(f"  Primera inferencia:  {r['first_inference_ms']:.1f} ms")
    print(f"  {'(ms)':<18}{'media':>9}{'mediana':>9}{'p95':>9}{'mín':>9}{'máx':>9}")
    rows = [("decodificación", r["decode_ms"]), ("preprocesamiento", r["preprocessing_ms"]),
            ("inferencia", r["inference_ms"]), ("total por imagen", r["total_per_image_ms"])]
    for name, s in rows:
        if s:
            print(f"  {name:<18}{s['mean_ms']:>9.2f}{s['median_ms']:>9.2f}{s['p95_ms']:>9.2f}"
                  f"{s['min_ms']:>9.2f}{s['max_ms']:>9.2f}")
    print(f"  Capacidad teórica:   ~{r['theoretical_images_per_second']:.0f} imágenes/s")
    print(f"  Nota: {r['note']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mide el tiempo de inferencia del modelo.")
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    parser.add_argument("--image", default=None, help="Imagen real para medir (opcional).")
    parser.add_argument("--repetitions", type=int, default=config.BENCHMARK_REPETITIONS)
    parser.add_argument("--warmup", type=int, default=config.BENCHMARK_WARMUP)
    parser.add_argument("--untrained-architecture", action="store_true",
                        help="Medir la arquitectura sin entrenar (solo costo de cómputo).")
    parser.add_argument("--output", default=None, help="JSON de salida (por defecto reports/benchmark/).")
    args = parser.parse_args(argv)

    from software.model_loader import ModelLoadError
    from software.predict import ImageValidationError

    image = Path(args.image) if args.image else None
    try:
        if args.untrained_architecture:
            with tempfile.TemporaryDirectory() as tmp:
                result = run_benchmark(build_untrained_model(Path(tmp)), image, args.repetitions, args.warmup,
                                       allow_untrained=True)
                result["model_path"] = "arquitectura de la Fase 5 sin entrenar (temporal)"
        else:
            result = run_benchmark(Path(args.model), image, args.repetitions, args.warmup)
    except ModelLoadError as exc:
        print(f"MODELO NO DISPONIBLE: {exc}\nUse --untrained-architecture para medir solo el costo de cómputo.",
              file=sys.stderr)
        return 1
    except (ImageValidationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print_report(result)
    out = Path(args.output) if args.output else \
        config.BENCHMARK_DIR / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  Guardado en: {out}")
    except OSError as exc:
        print(f"Advertencia: no se pudo guardar {out}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
