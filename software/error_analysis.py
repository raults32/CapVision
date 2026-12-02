"""Análisis de errores de clasificación.

Produce un CSV por imagen y un resumen con:
- aciertos, defectuosas aprobadas (FP) y buenas rechazadas (FN);
- casos dudosos (score a menos de ``NEAR_THRESHOLD_MARGIN`` del umbral);
- tipos de defecto más difíciles (tasa de aprobación por ``defect_type``);
- posibles problemas de iluminación y enfoque (mismas métricas que la Fase 4);
- posibles inconsistencias de etiquetado (errores con score muy seguro).

Nunca modifica imágenes ni etiquetas: solo señala casos para revisión humana.
Los errores del conjunto de PRUEBA documentan limitaciones; no deben usarse
para volver a ajustar el mismo modelo.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from software import config
from software.dataset_manager import read_image

ERROR_FIELDS = ["image_id", "cap_id", "relative_path", "true_label", "predicted_label", "model_score",
                "decision_threshold", "correct", "error_type", "defect_type",
                "near_threshold", "review_label", "brightness", "blur"]

OK = "correcta"
FALSE_POSITIVE = "defectuosa_aprobada"     # FP
FALSE_NEGATIVE = "buena_rechazada"         # FN
CONFIDENT_ERROR_MARGIN = 0.40              # error con |score - umbral| > 0.40 -> revisar etiqueta


def load_defect_types(metadata_csv: Path) -> dict[str, str]:
    """``image_id -> defect_type`` desde images.csv (vacío si no existe)."""
    metadata_csv = Path(metadata_csv)
    if not metadata_csv.is_file():
        return {}
    reader = csv.DictReader(io.StringIO(metadata_csv.read_text(encoding="utf-8-sig")))
    return {r["image_id"]: r.get("defect_type", "") for r in reader}


def classify_rows(predictions: list[dict], threshold: float, defect_types: dict[str, str] | None = None,
                  margin: float = config.NEAR_THRESHOLD_MARGIN) -> list[dict]:
    """Añade predicción, tipo de error y señales a cada fila de ``predictions``.

    ``predictions``: dicts con ``image_id, cap_id, relative_path, label (0/1), score``.
    """
    defect_types = defect_types or {}
    out = []
    for p in predictions:
        true, score = int(p["label"]), float(p["score"])
        pred = int(score >= threshold)
        error = OK if pred == true else (FALSE_POSITIVE if true == 0 else FALSE_NEGATIVE)
        out.append({
            "image_id": p["image_id"], "cap_id": p.get("cap_id", ""), "relative_path": p["relative_path"],
            "true_label": true, "predicted_label": pred, "model_score": round(score, 6),
            "decision_threshold": threshold, "correct": pred == true, "error_type": error,
            "defect_type": defect_types.get(p["image_id"], p.get("defect_type", "")),
            "near_threshold": abs(score - threshold) < margin,
            "review_label": error != OK and abs(score - threshold) > CONFIDENT_ERROR_MARGIN,
            "brightness": "", "blur": "",
        })
    return out


def add_quality(rows: list[dict], dataset_dir: Path, only_errors: bool = True) -> None:
    """Calcula brillo y enfoque (Fase 4) para errores y casos dudosos."""
    from software.dataset_validator import blur_score, brightness
    for r in rows:
        if only_errors and r["correct"] and not r["near_threshold"]:
            continue
        image = read_image(Path(dataset_dir) / r["relative_path"])
        if image is not None:
            r["brightness"] = round(brightness(image), 1)
            r["blur"] = round(blur_score(image), 1)


def summarize(rows: list[dict]) -> dict:
    """Resumen agregado del análisis (solo conteos reales)."""
    counts = Counter(r["error_type"] for r in rows)
    malas = [r for r in rows if r["true_label"] == 0]
    by_defect: dict[str, dict] = {}
    for r in malas:
        d = by_defect.setdefault(r["defect_type"] or "sin_registro", {"total": 0, "aprobadas": 0})
        d["total"] += 1
        d["aprobadas"] += r["error_type"] == FALSE_POSITIVE
    for d in by_defect.values():
        d["tasa_aprobacion"] = round(d["aprobadas"] / d["total"], 4)
    hardest = sorted((k for k, v in by_defect.items() if v["aprobadas"]),
                     key=lambda k: -by_defect[k]["tasa_aprobacion"])
    errors = [r for r in rows if not r["correct"]]
    lighting = [r["relative_path"] for r in errors
                if r["brightness"] != "" and not config.BRIGHTNESS_MIN <= r["brightness"] <= config.BRIGHTNESS_MAX]
    focus = [r["relative_path"] for r in errors if r["blur"] != "" and r["blur"] < config.BLUR_THRESHOLD]
    return {
        "total": len(rows),
        "correct": counts.get(OK, 0),
        "defects_approved": counts.get(FALSE_POSITIVE, 0),
        "goods_rejected": counts.get(FALSE_NEGATIVE, 0),
        "near_threshold": sum(r["near_threshold"] for r in rows),
        "by_defect_type": by_defect,
        "hardest_defect_types": hardest,
        "possible_lighting_issues": lighting,
        "possible_focus_issues": focus,
        "possible_label_issues": [r["relative_path"] for r in rows if r["review_label"]],
        "note": "Señales orientativas para revisión humana; no se modificó ninguna etiqueta.",
    }


def write_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_gallery(rows: list[dict], dataset_dir: Path, path: Path, max_images: int = 40,
                 thumb: int = 160) -> Path | None:
    """Mosaico PNG local de los errores (y casos dudosos) con su score. ``None`` si no hay casos."""
    cases = [r for r in rows if not r["correct"]] + [r for r in rows if r["correct"] and r["near_threshold"]]
    cases = cases[:max_images]
    if not cases:
        return None
    cols = min(5, len(cases))
    rows_n = (len(cases) + cols - 1) // cols
    canvas = np.full((rows_n * (thumb + 40), cols * thumb, 3), 255, np.uint8)
    for i, r in enumerate(cases):
        image = read_image(Path(dataset_dir) / r["relative_path"])
        if image is None:
            continue
        h, w = image.shape[:2]
        scale = thumb / max(h, w)
        small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        y0, x0 = (i // cols) * (thumb + 40), (i % cols) * thumb
        canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        color = (48, 114, 244) if r["error_type"] == FALSE_POSITIVE else (
            (224, 125, 37) if r["error_type"] == FALSE_NEGATIVE else (102, 102, 102))
        label = {FALSE_POSITIVE: "FP mala aprob.", FALSE_NEGATIVE: "FN buena rech.", OK: "dudosa"}[r["error_type"]]
        cv2.putText(canvas, label, (x0 + 4, y0 + thumb + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"score {r['model_score']:.3f}", (x0 + 4, y0 + thumb + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", canvas)
    if not ok:
        return None
    path.write_bytes(buffer.tobytes())
    return path
