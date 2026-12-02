"""Sesiones de inspección en tiempo real (Fase 8).

Cada ejecución crea una carpeta nueva (nunca sobrescribe otra)::

    sessions/session_20261202_004300/
    ├── session_config.json   modelo, umbral, cámara/video, ROI, presencia, estabilización
    ├── inspections.csv       una fila por inspección
    ├── inspections.jsonl     una línea JSON por inspección
    ├── summary.json          contadores, porcentajes, latencias (al exportar y al cerrar)
    └── evidence/             SOLO capturas pedidas explícitamente (tecla C)

Los porcentajes de aprobación y rechazo se calculan sobre las inspecciones con
DECISIÓN VÁLIDA (aprobadas + rechazadas). No son accuracy: sin las etiquetas
reales de las tapas inspeccionadas no puede medirse la exactitud.
"""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from software import config
from software import inspection_result as ir


class SessionError(OSError):
    """No se pudo crear o escribir la sesión."""


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


class SessionManager:
    """Registra inspecciones de una sesión de forma idempotente."""

    def __init__(self, base_dir: Path | None = None, config_data: dict | None = None,
                 enabled: bool = config.SESSION_LOG_ENABLED, now: datetime | None = None):
        self.enabled = enabled
        self.started = now or datetime.now()
        stem = f"session_{self.started.strftime('%Y%m%d_%H%M%S')}"
        self.session_id = stem
        self.path: Path | None = None
        self.counts = {s: 0 for s in ir.INSPECTION_STATUSES}
        self.errors: list[str] = []
        self.inspection_times: list[float] = []
        self.inference_times: list[float] = []
        self._ids: set[str] = set()
        self._counter = 0
        self.ended: datetime | None = None
        self.config_data = dict(config_data or {})
        if not enabled:
            return
        base = Path(base_dir) if base_dir is not None else config.SESSIONS_DIR
        try:
            base.mkdir(parents=True, exist_ok=True)
            candidate, n = base / stem, 1
            while True:
                try:
                    candidate.mkdir()          # atómico: nunca se reutiliza una sesión existente
                    break
                except FileExistsError:
                    n += 1
                    candidate = base / f"{stem}_{n}"
            self.path = candidate
            self.session_id = candidate.name
            self.config_data.update(session_id=self.session_id, started=self.started.isoformat(timespec="seconds"))
            _write_json(self.path / "session_config.json", self.config_data)
        except OSError as exc:
            raise SessionError(f"No se pudo crear la sesión en {base}: {exc}") from exc

    # -- Identificadores ---------------------------------------------------------

    def next_inspection_id(self) -> str:
        self._counter += 1
        return f"INS-{self._counter:06d}"

    # -- Registro -----------------------------------------------------------------

    def record(self, result: ir.InspectionResult) -> bool:
        """Registra la inspección una sola vez. Devuelve ``False`` si ya estaba registrada."""
        if result.inspection_id in self._ids:
            return False
        self._ids.add(result.inspection_id)
        self.counts[result.status] += 1
        if result.inspection_time_ms is not None and result.status != ir.INCOMPLETE:
            self.inspection_times.append(result.inspection_time_ms)
        if result.inference_time_ms is not None:
            self.inference_times.append(result.inference_time_ms)
        if result.status == ir.ERROR and result.error_message:
            self.errors.append(f"{result.inspection_id}: {result.error_message}")
        if self.path is None:
            return True
        try:
            csv_path = self.path / "inspections.csv"
            new = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=ir.CSV_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(result.csv_row())
            with (self.path / "inspections.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(result.to_json() + "\n")
        except OSError as exc:
            raise SessionError(f"No se pudo registrar la inspección {result.inspection_id}: {exc}") from exc
        return True

    def note_error(self, message: str) -> None:
        """Errores del sistema que no son inspecciones (cámara, calibración, escritura)."""
        self.errors.append(f"{datetime.now().isoformat(timespec='seconds')}: {message}")

    def save_evidence(self, image: np.ndarray, label: str = "manual") -> Path | None:
        """Guarda una imagen SOLO cuando el usuario lo pide (tecla C)."""
        if self.path is None:
            return None
        folder = self.path / "evidence"
        folder.mkdir(exist_ok=True)
        stem = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{label}"
        ok, buffer = cv2.imencode(f".{config.EVIDENCE_FORMAT}", image)
        if not ok:
            raise SessionError("No se pudo codificar la imagen de evidencia.")
        path = folder / f"{stem}.{config.EVIDENCE_FORMAT}"
        try:
            path.write_bytes(buffer.tobytes())
        except OSError as exc:
            raise SessionError(f"No se pudo guardar la evidencia: {exc}") from exc
        return path

    # -- Resumen -------------------------------------------------------------------

    def summary(self, performance: dict | None = None) -> dict:
        approved, rejected = self.counts[ir.APPROVED], self.counts[ir.REJECTED]
        decided = approved + rejected
        end = self.ended or datetime.now()
        duration_s = (end - self.started).total_seconds()

        def p95(values):
            return float(np.percentile(values, 95)) if values else None

        return {
            "session_id": self.session_id,
            "started": self.started.isoformat(timespec="seconds"),
            "ended": self.ended.isoformat(timespec="seconds") if self.ended else None,
            "duration_s": duration_s,
            "model_version": (self.config_data.get("model") or {}).get("version"),
            "threshold": (self.config_data.get("model") or {}).get("threshold"),
            "approved": approved,
            "rejected": rejected,
            "review_required": self.counts[ir.REVIEW_REQUIRED],
            "incomplete": self.counts[ir.INCOMPLETE],
            "errors": self.counts[ir.ERROR],
            "valid_decisions": decided,
            "total_inspections": sum(self.counts.values()),
            "approval_rate": approved / decided if decided else None,
            "rejection_rate": rejected / decided if decided else None,
            "mean_inspection_ms": statistics.fmean(self.inspection_times) if self.inspection_times else None,
            "p95_inspection_ms": p95(self.inspection_times),
            "mean_inference_ms": statistics.fmean(self.inference_times) if self.inference_times else None,
            "inspections_per_minute": (sum(self.counts.values()) / duration_s * 60) if duration_s > 0 else None,
            "system_errors": list(self.errors),
            "performance": performance,
            "note": ("Los porcentajes se calculan sobre decisiones válidas y NO son exactitud: "
                     "se desconocen las etiquetas reales de las tapas inspeccionadas."),
        }

    def export_summary(self, performance: dict | None = None) -> Path | None:
        if self.path is None:
            return None
        path = self.path / "summary.json"
        try:
            _write_json(path, self.summary(performance))
        except OSError as exc:
            raise SessionError(f"No se pudo exportar el resumen: {exc}") from exc
        return path

    def close(self, performance: dict | None = None) -> Path | None:
        """Marca el fin de la sesión y escribe ``summary.json``."""
        if self.ended is None:
            self.ended = datetime.now()
        return self.export_summary(performance)
