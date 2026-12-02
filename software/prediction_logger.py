"""Historial de predicciones operativas (Fase 7).

Escribe cada resultado en::

    reports/predictions/
    ├── predictions.csv      una fila por predicción (fácil de abrir en Excel)
    └── predictions.jsonl    un objeto JSON por línea (estructura completa)

Estos registros son de USO OPERATIVO: describen qué decidió el sistema con
imágenes sin etiqueta. NO son resultados de evaluación; las métricas oficiales
del modelo están en ``experiments/<run>/evaluation/`` (Fase 6). Cada registro
lleva ``record_type = "prediccion_operativa"`` para distinguirlo.

No se guardan fotografías: solo el nombre y la ruta de la imagen analizada.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from software import config
from software.prediction_result import PredictionResult

RECORD_TYPE = "prediccion_operativa"

# Columnas del CSV (las listas se unen con " | ").
LOG_FIELDS: tuple[str, ...] = (
    "record_type", "prediction_id", "timestamp", "image_name", "image_path", "model_version",
    "predicted_class", "class_name", "score_good", "score_bad", "threshold", "approved", "status",
    "inference_time_ms", "preprocessing_time_ms", "total_processing_time_ms",
    "image_width", "image_height", "warnings", "error_message",
)


class PredictionLogError(OSError):
    """No se pudo escribir el historial (permisos, disco lleno, archivo abierto en Excel...)."""


def result_row(result: PredictionResult) -> dict:
    """Fila plana para CSV; ``None`` se escribe como celda vacía."""
    data = result.to_dict()
    data["record_type"] = RECORD_TYPE
    data["warnings"] = " | ".join(result.warnings)
    return {k: ("" if data.get(k) is None else data.get(k)) for k in LOG_FIELDS}


def write_results_csv(results: list[PredictionResult], path: Path) -> Path:
    """Exporta resultados a un CSV nuevo (sobrescribe ``path``)."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as handle:   # BOM: Excel muestra bien los acentos
            writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(result_row(r) for r in results)
    except OSError as exc:
        raise PredictionLogError(f"No se pudo escribir {path}: {exc}") from exc
    return path


def write_results_json(results: list[PredictionResult], path: Path, summary: dict | None = None) -> Path:
    """Exporta resultados (y un resumen opcional) a un JSON nuevo."""
    path = Path(path)
    payload = {"record_type": RECORD_TYPE, "summary": summary, "results": [r.to_dict() for r in results]}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:
        raise PredictionLogError(f"No se pudo escribir {path}: {exc}") from exc
    return path


class PredictionLogger:
    """Agrega resultados al historial sin duplicarlos.

    Args:
        enabled: con ``False`` no se escribe nada (``config.PREDICTION_LOG_ENABLED``).
        directory: carpeta del historial (``reports/predictions`` por defecto).
    """

    def __init__(self, enabled: bool = config.PREDICTION_LOG_ENABLED, directory: Path = config.PREDICTIONS_DIR):
        self.enabled = enabled
        self.directory = Path(directory)
        self.csv_path = self.directory / config.PREDICTIONS_CSV.name
        self.jsonl_path = self.directory / config.PREDICTIONS_JSONL.name
        self._logged: set[str] | None = None

    def _known_ids(self) -> set[str]:
        """IDs ya registrados (se leen una vez del CSV existente)."""
        if self._logged is None:
            self._logged = set()
            if self.csv_path.is_file():
                try:
                    with self.csv_path.open(newline="", encoding="utf-8-sig") as handle:
                        self._logged = {row["prediction_id"] for row in csv.DictReader(handle) if row.get("prediction_id")}
                except (OSError, KeyError, csv.Error) as exc:
                    raise PredictionLogError(f"No se pudo leer el historial {self.csv_path}: {exc}") from exc
        return self._logged

    def log(self, result: PredictionResult) -> bool:
        """Registra ``result``. Devuelve ``False`` si está desactivado o ya estaba registrado."""
        if not self.enabled:
            return False
        known = self._known_ids()
        if result.prediction_id in known:
            return False
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            new_file = not self.csv_path.is_file() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(result_row(result))
            record = {"record_type": RECORD_TYPE, **result.to_dict()}
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise PredictionLogError(
                f"No se pudo escribir el historial en {self.directory} "
                f"(¿archivo abierto en otro programa o sin permisos?): {exc}"
            ) from exc
        known.add(result.prediction_id)
        return True

    def read_jsonl(self) -> list[dict]:
        """Lee todos los registros JSONL (para revisiones y pruebas)."""
        if not self.jsonl_path.is_file():
            return []
        lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
