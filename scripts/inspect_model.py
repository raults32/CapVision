"""Inspección de la arquitectura de la CNN (sin entrenar).

    python -m scripts.inspect_model

Construye y compila el modelo, muestra ``summary()``, formas, capas,
activaciones, parámetros y dispositivos, ejecuta una propagación hacia adelante
con un tensor sintético y escribe:

- ``reports/model/model_summary.txt``
- ``reports/model/model_architecture.json``
- ``reports/model/model_diagram.png`` (solo si pydot y Graphviz están instalados;
  son OPCIONALES y no forman parte de requirements.txt)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from software import config  # noqa: E402
from software import model as cnn  # noqa: E402


def layer_rows(model) -> list[dict]:
    rows = []
    for layer in model.layers:
        cfg = layer.get_config()
        rows.append({
            "name": layer.name,
            "type": type(layer).__name__,
            "output_shape": str(tuple(layer.output.shape)),
            "activation": cfg.get("activation", "-"),
            "params": int(layer.count_params()),
        })
    return rows


def describe(model) -> dict:
    devices = [d.device_type + ":" + d.name.split(":")[-1] for d in tf.config.list_logical_devices()]
    return {
        "name": model.name,
        "input_shape": str(tuple(model.input_shape)),
        "output_shape": str(tuple(model.output_shape)),
        "layers": layer_rows(model),
        "parameters": cnn.count_params(model),
        "expected_parameters": cnn.expected_param_count(),
        "devices": devices,
        "gpu_available": bool(tf.config.list_physical_devices("GPU")),
        "tensorflow_version": tf.__version__,
        "keras_version": __import__("keras").__version__,
        "class_mapping": dict(config.CLASS_MAPPING),
        "decision_threshold": config.DECISION_THRESHOLD,
        "state": [cnn.STATE_BUILT, cnn.STATE_COMPILED],
    }


def try_diagram(model, path: Path) -> str:
    if importlib.util.find_spec("pydot") is None or shutil.which("dot") is None:
        return "omitido (pydot/Graphviz no instalados; son opcionales)"
    import keras
    keras.utils.plot_model(model, to_file=str(path), show_shapes=True, show_layer_activations=True)
    return str(path.relative_to(config.PROJECT_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspecciona la arquitectura de la CNN.")
    parser.add_argument("--output", type=Path, default=config.MODEL_REPORTS_DIR, help="carpeta de reportes")
    args = parser.parse_args(argv)

    cnn_model = cnn.create_model()
    lines: list[str] = []
    cnn_model.summary(print_fn=lambda line, **_: lines.append(line))
    info = describe(cnn_model)

    batch = np.random.default_rng(config.RANDOM_SEED).integers(0, 256, (2, *cnn.default_input_shape()))
    check = cnn.check_prediction(cnn_model, batch.astype(np.float32))
    info["forward_check"] = {
        "batch_shape": list(batch.shape),
        "output_finite_in_0_1": True,
        "note": "modelo SIN entrenar: las probabilidades no son clasificaciones",
    }

    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "model_summary.txt"
    tabla = [f"{r['name']:<14} {r['type']:<24} {r['output_shape']:<22} {r['activation']:<8} {r['params']:>8,}"
             for r in info["layers"]]
    p = info["parameters"]
    text = "\n".join([
        f"Modelo: {info['name']} (arquitectura v{config.MODEL_ARCHITECTURE_VERSION})",
        f"TensorFlow {info['tensorflow_version']} / Keras {info['keras_version']}",
        f"Entrada: {info['input_shape']}   Salida: {info['output_shape']}",
        f"Mapeo de clases: {info['class_mapping']} (salida = P(buena))",
        f"Umbral provisional: {info['decision_threshold']}",
        "",
        *lines,
        "",
        f"{'capa':<14} {'tipo':<24} {'salida':<22} {'activ.':<8} {'params':>8}",
        *tabla,
        "",
        f"Parámetros entrenables: {p['trainable']:,}",
        f"Parámetros no entrenables: {p['non_trainable']:,}",
        f"Total: {p['total']:,} (teórico {info['expected_parameters']:,})",
        f"Dispositivos: {', '.join(info['devices'])}",
        "Estado: construido y compilado; NO entrenado.",
    ])
    summary_path.write_text(text + "\n", encoding="utf-8")
    arch_path = args.output / "model_architecture.json"
    arch = {"summary": info, "keras_config": json.loads(cnn_model.to_json())}
    arch_path.write_text(json.dumps(arch, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    diagram = try_diagram(cnn_model, args.output / "model_diagram.png")

    print(text)
    print("-" * 64)
    print(f"Forward de prueba: salida {len(check['probabilities'])}x1 finita en [0, 1] (modelo sin entrenar)")
    print(f"Resumen: {summary_path.relative_to(config.PROJECT_ROOT)}")
    print(f"Arquitectura JSON: {arch_path.relative_to(config.PROJECT_ROOT)}")
    print(f"Diagrama: {diagram}")
    return 0 if p["total"] == info["expected_parameters"] else 1


if __name__ == "__main__":
    sys.exit(main())
