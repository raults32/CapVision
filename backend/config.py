"""Configuración del backend web (Fase 9).

Los valores pueden cambiarse con variables de entorno ``TAPAVISION_*`` sin
modificar el código. Los parámetros temporales de inspección son PROVISIONALES:
las imágenes llegan por Wi-Fi a ~2 por segundo (no a 30 fps como con la webcam
de la Fase 8), por lo que se cuentan menos fotogramas por ciclo. Deben
validarse con el iPhone y el montaje real.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from software import config as sw

PROJECT_ROOT = sw.PROJECT_ROOT
# Rechaza si P(mala) >= 0.25, es decir, aprueba solo con P(buena) > 0.75.
# Con 0.70 (antes) se aprobaba con P(buena) > 0.30 y pasaban 3 de 15 malas en test
# (run_20261203_170926_clahe_bordes_tapa). Se puede cambiar con TAPAVISION_DEFECT_THRESHOLD.
DEFECT_THRESHOLD = 0.25


def _env(name: str, default, kind=str):
    raw = os.environ.get(f"TAPAVISION_{name}")
    if raw is None or raw == "":
        return default
    if kind is bool:
        return raw.strip().lower() in ("1", "true", "si", "sí", "yes")
    return kind(raw)


@dataclass
class WebInspectionParams:
    """Parámetros de la máquina de estados adaptados a fotogramas enviados por red."""

    frames_on: int = 2               # 2 envíos seguidos con tapa (~1 s a 500 ms)
    frames_off: int = 2              # 2 envíos seguidos vacíos para considerar retirada
    min_on_ms: float = 0.0
    stabilization_ms: float = 300.0  # exige al menos un envío más con la tapa quieta
    min_absence_ms: float = 0.0
    inference_interval_ms: float = 0.0
    max_inspection_ms: float = 15000.0   # tolera la latencia de la red
    max_invalid_frames: int = 3
    window: int = 3                  # predicciones por inspección (3–5)
    strategy: str = sw.PREDICTION_STRATEGY
    calibration_frames: int = 5      # fotogramas del fondo vacío enviados al calibrar


@dataclass
class Settings:
    model_path: Path = field(default_factory=lambda: Path(_env("MODEL_PATH", str(sw.MODEL_PATH))))
    frontend_dist: Path = field(default_factory=lambda: Path(_env("FRONTEND_DIST",
                                                                  str(PROJECT_ROOT / "frontend" / "dist"))))
    certs_dir: Path = field(default_factory=lambda: Path(_env("CERTS_DIR", str(PROJECT_ROOT / "certs"))))
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env("PORT", 8000, int))
    # Límites de seguridad para una red local
    max_upload_bytes: int = field(default_factory=lambda: _env("MAX_UPLOAD_BYTES", 6 * 1024 * 1024, int))
    min_image_side: int = 64
    max_image_side: int = 4096
    max_calibration_frames: int = 10
    max_concurrent_inferences: int = field(default_factory=lambda: _env("MAX_CONCURRENT", 1, int))
    queue_timeout_s: float = 8.0          # espera máxima por un turno de inferencia
    session_ttl_s: float = field(default_factory=lambda: _env("SESSION_TTL_S", 300.0, float))
    max_sessions: int = 20
    model_retry_s: float = 30.0           # si no hay modelo, vuelve a intentarlo cada 30 s
    # ROI (misma lógica que la Fase 8: cuadrado centrado sobre el lado menor)
    roi_size_ratio: float = sw.ROI_SIZE_RATIO
    roi_offset_x: float = sw.ROI_OFFSET_X
    roi_offset_y: float = sw.ROI_OFFSET_Y
    inspection: WebInspectionParams = field(default_factory=WebInspectionParams)
    # Orígenes extra para CORS (solo desarrollo; con el proxy de Vite no hace falta)
    cors_origins: list[str] = field(default_factory=lambda: [o for o in _env("CORS_ORIGINS", "").split(",") if o])
    check_quality: bool = field(default_factory=lambda: _env("QUALITY_WARNINGS", True, bool))
    defect_threshold: float = field(default_factory=lambda: _env("DEFECT_THRESHOLD", DEFECT_THRESHOLD, float))

    def __post_init__(self):
        if not 0 < self.defect_threshold < 1:
            raise ValueError("TAPAVISION_DEFECT_THRESHOLD debe estar entre 0 y 1 (excluidos).")

    @property
    def cert_file(self) -> Path:
        return self.certs_dir / "server.crt"

    @property
    def key_file(self) -> Path:
        return self.certs_dir / "server.key"
