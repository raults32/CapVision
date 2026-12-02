"""Reporte de estadísticas del dataset con gráficas de Matplotlib.

    python -m scripts.dataset_report

Genera en reports/dataset/:
    dataset_report.json         estadísticas reutilizables por otros módulos
    01_clases.png               distribución de clases
    02_conjuntos.png            distribución de train/validation/test
    03_resoluciones.png         resoluciones de las imágenes
    04_calidad.png              brillo y enfoque frente a sus umbrales

Si el dataset está vacío no se generan gráficas ni estadísticas inventadas:
el JSON lo indica explícitamente.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventanas: solo archivos
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software.dataset_manager import DatasetError, DatasetManager, write_bytes_atomic  # noqa: E402
from software.dataset_split import SPLIT_NAMES, load_split  # noqa: E402
from software.dataset_validator import REVIEW_CODES, ValidationReport, validate_dataset  # noqa: E402

# Paleta categórica validada para daltonismo (azul / naranja). Verde y rojo se
# evitan a propósito: se reservan para estados de éxito/error.
CLASS_COLORS = {"buenas": "#257de0", "malas": "#f47230"}
SINGLE_COLOR = "#257de0"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SPLIT_LABELS = {"train": "Entrenamiento", "validation": "Validación", "test": "Prueba"}


def _summary(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"min": round(min(values), 2), "median": round(statistics.median(values), 2), "max": round(max(values), 2)}


def build_report(manager: DatasetManager, validation: ValidationReport, split: dict | None) -> dict:
    """Reúne estadísticas reales a partir de metadatos, validación y división."""
    stats = manager.stats()
    total = stats["total_images"]
    counts = validation.counts_by_code()
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_empty": total == 0,
        "class_mapping": dict(config.CLASS_MAPPING),
        **stats,
        "target_images_per_class": list(config.TARGET_IMAGES_PER_CLASS),
        "duplicates": len(validation.paths_with("duplicado_exacto", "duplicado_con_etiquetas_distintas")),
        "near_duplicates": len(validation.paths_with("posible_casi_duplicado")),
        "corrupt_or_unreadable": len(validation.paths_with("imagen_corrupta", "archivo_vacio", "formato_no_compatible")),
        "lighting_warnings": len(validation.paths_with("muy_oscura", "muy_clara")),
        "focus_warnings": len(validation.paths_with("posible_desenfoque")),
        "low_resolution": len(validation.paths_with("resolucion_baja")),
        "pending_review": len(validation.paths_with(*REVIEW_CODES)),
        "validation_errors": len(validation.errors),
        "validation_warnings": len(validation.warnings),
        "issues_by_code": counts,
        "quality": {
            "brightness": _summary([m.brightness for m in validation.metrics]),
            "blur_laplacian_variance": _summary([m.blur for m in validation.metrics]),
            "thresholds": {
                "brightness_min": config.BRIGHTNESS_MIN,
                "brightness_max": config.BRIGHTNESS_MAX,
                "blur_threshold": config.BLUR_THRESHOLD,
            },
        },
        "resolutions": dict(Counter(f"{m.width}x{m.height}" for m in validation.metrics).most_common()),
        "splits": None,
    }
    if total == 0:
        report["message"] = "El dataset está vacío: todavía no se han capturado ni importado imágenes."
    if split is not None:
        cfg = split["config"]
        current = hashlib.sha256(manager.metadata_csv.read_bytes()).hexdigest() if manager.metadata_csv.exists() else ""
        report["splits"] = {
            "seed": cfg.get("seed"),
            "group_by": cfg.get("group_by"),
            "created_at": cfg.get("created_at"),
            "outdated": bool(cfg.get("metadata_sha256")) and cfg.get("metadata_sha256") != current,
            "distribution": {
                name: {label: sum(1 for r in rows if r["label"] == label) for label in config.CLASS_MAPPING}
                for name, rows in split["splits"].items()
            },
        }
    return report


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, color=TEXT, fontsize=12, loc="left", pad=12)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label_bars(ax, bars) -> None:
    for bar in bars:
        height = bar.get_height()
        if height:
            ax.annotate(f"{int(height)}", (bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", color=TEXT, fontsize=9)


def make_charts(report: dict, validation: ValidationReport, output_dir: Path) -> list[Path]:
    """Genera las cuatro gráficas. Devuelve las rutas creadas (ninguna si está vacío)."""
    if report["dataset_empty"]:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    labels = list(config.CLASS_MAPPING)

    # 1. Distribución de clases.
    fig, ax = plt.subplots(figsize=(6, 4))
    values = [report["images_by_label"][label] for label in labels]
    bars = ax.bar([f"{l} ({config.CLASS_MAPPING[l]})" for l in labels], values,
                  color=[CLASS_COLORS[l] for l in labels], width=0.5)
    _label_bars(ax, bars)
    _style(ax, "Imágenes por clase", "Imágenes")
    paths.append(_save(fig, output_dir / "01_clases.png"))

    # 2. Distribución de conjuntos.
    fig, ax = plt.subplots(figsize=(7, 4))
    if report["splits"]:
        dist = report["splits"]["distribution"]
        x = range(len(SPLIT_NAMES))
        width = 0.36
        for i, label in enumerate(labels):
            offset = (i - 0.5) * (width + 0.02)
            bars = ax.bar([p + offset for p in x], [dist[s][label] for s in SPLIT_NAMES], width=width,
                          color=CLASS_COLORS[label], label=label)
            _label_bars(ax, bars)
        ax.set_xticks(list(x), [SPLIT_LABELS[s] for s in SPLIT_NAMES])
        ax.legend(frameon=False, labelcolor=TEXT_SECONDARY)
        title = "Imágenes por conjunto" + (" (DESACTUALIZADA)" if report["splits"]["outdated"] else "")
        _style(ax, title, "Imágenes")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Todavía no se ha generado la división\n(python -m scripts.split_dataset)",
                ha="center", va="center", color=TEXT_SECONDARY)
    paths.append(_save(fig, output_dir / "02_conjuntos.png"))

    # 3. Resoluciones (las 10 más frecuentes).
    fig, ax = plt.subplots(figsize=(7, 4))
    items = list(report["resolutions"].items())[:10]
    if items:
        bars = ax.bar([k for k, _ in items], [v for _, v in items], color=SINGLE_COLOR, width=0.5)
        _label_bars(ax, bars)
        ax.tick_params(axis="x", rotation=30)
    _style(ax, "Resoluciones (ancho x alto)", "Imágenes")
    paths.append(_save(fig, output_dir / "03_resoluciones.png"))

    # 4. Indicadores de calidad.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    bright = [m.brightness for m in validation.metrics]
    blur = [m.blur for m in validation.metrics]
    ax1.hist(bright, bins=20, range=(0, 255), color=SINGLE_COLOR, edgecolor="white")
    for limit in (config.BRIGHTNESS_MIN, config.BRIGHTNESS_MAX):
        ax1.axvline(limit, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    _style(ax1, "Brillo medio (umbrales orientativos)", "Imágenes")
    ax1.set_xlabel("0 = negro, 255 = blanco", color=TEXT_SECONDARY)
    ax2.hist(blur, bins=20, color=SINGLE_COLOR, edgecolor="white")
    ax2.axvline(config.BLUR_THRESHOLD, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    _style(ax2, "Enfoque: varianza del Laplaciano", "Imágenes")
    ax2.set_xlabel(f"menor que {config.BLUR_THRESHOLD:g} = posible desenfoque", color=TEXT_SECONDARY)
    paths.append(_save(fig, output_dir / "04_calidad.png"))
    return paths


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    manager = DatasetManager()
    try:
        validation = validate_dataset(manager)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 1
    report = build_report(manager, validation, load_split(manager.splits_dir))
    output_dir = config.DATASET_REPORTS_DIR
    charts = make_charts(report, validation, output_dir)
    report["charts"] = [p.name for p in charts]
    json_path = output_dir / "dataset_report.json"
    write_bytes_atomic(json_path, json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"))

    if report["dataset_empty"]:
        print(report["message"])
    else:
        by = report["images_by_label"]
        print(f"Imágenes: {report['total_images']} (buenas {by['buenas']}, malas {by['malas']})")
        print(f"Taparroscas físicas: {report['physical_caps']}   Lotes: {report['lots']}   "
              f"Sin cap_id: {report['pending_cap_id']}")
        print(f"Duplicados: {report['duplicates']}   Corruptas: {report['corrupt_or_unreadable']}   "
              f"Iluminación: {report['lighting_warnings']}   Enfoque: {report['focus_warnings']}   "
              f"Pendientes de revisión: {report['pending_review']}")
        if report["splits"]:
            print("División: " + ", ".join(f"{s}={sum(v.values())}" for s, v in report["splits"]["distribution"].items())
                  + (" (DESACTUALIZADA: vuelva a ejecutar split_dataset)" if report["splits"]["outdated"] else ""))
        else:
            print("División: no generada.")
    print(f"Reporte: {json_path.relative_to(config.PROJECT_ROOT).as_posix()}"
          + (f" y {len(charts)} gráficas" if charts else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
