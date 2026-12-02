"""Configuración centralizada del proyecto.

Todas las rutas se calculan a partir de la ubicación de este archivo con
``pathlib``, de modo que el proyecto funciona en cualquier computadora sin
rutas absolutas. Los demás módulos deben importar las rutas y parámetros desde
aquí en lugar de escribirlos directamente.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas del proyecto (definitivas)
# ---------------------------------------------------------------------------

# Carpeta raíz del repositorio: software/config.py -> software/ -> raíz
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

SOFTWARE_DIR: Path = PROJECT_ROOT / "software"
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
GOOD_DIR: Path = DATASET_DIR / "buenas"
BAD_DIR: Path = DATASET_DIR / "malas"
MODELS_DIR: Path = PROJECT_ROOT / "models"
CAPTURES_DIR: Path = PROJECT_ROOT / "captures"   # capturas de prueba (Fase 3), fuera de Git

# Carpetas que deben existir para que el proyecto funcione.
REQUIRED_DIRECTORIES: tuple[Path, ...] = (
    SOFTWARE_DIR,
    DATASET_DIR,
    GOOD_DIR,
    BAD_DIR,
    MODELS_DIR,
    CAPTURES_DIR,
)

# ---------------------------------------------------------------------------
# Mapeo de clases (definitivo)
# ---------------------------------------------------------------------------

# Nombre de la carpeta del dataset -> etiqueta numérica.
# 1 = TRUE = taparrosca aprobada; 0 = FALSE = taparrosca no aprobada.
CLASS_MAPPING: dict[str, int] = {
    "malas": 0,
    "buenas": 1,
}

# Etiqueta numérica -> nombre de la clase (útil para mostrar resultados).
LABEL_TO_CLASS: dict[int, str] = {label: name for name, label in CLASS_MAPPING.items()}

# ---------------------------------------------------------------------------
# Parámetros PROVISIONALES
# ---------------------------------------------------------------------------
# Los siguientes valores son puntos de partida razonables para una CNN pequeña
# o aprendizaje por transferencia. Se ajustarán en las fases de dataset,
# entrenamiento y evaluación con datos reales. No deben considerarse finales.

IMAGE_SIZE: tuple[int, int] = (224, 224)   # PROVISIONAL: resolución de entrada (alto, ancho)
IMAGE_CHANNELS: int = 3                    # PROVISIONAL: imágenes a color (RGB)
BATCH_SIZE: int = 32                       # PROVISIONAL
EPOCHS: int = 20                           # PROVISIONAL
LEARNING_RATE: float = 1e-3                # PROVISIONAL
RANDOM_SEED: int = 42                      # PROVISIONAL: reproducibilidad de divisiones
SPLIT_RATIOS: dict[str, float] = {         # PROVISIONAL: propuesta 70/15/15 del README
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
CONFIDENCE_THRESHOLD: float = 0.5          # PROVISIONAL: se ajustará con el conjunto de validación

# Extensiones de imagen aceptadas en el dataset.
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------------------------------------------
# Cámara y captura (Fase 3)
# ---------------------------------------------------------------------------
# La resolución y los FPS son SOLICITADOS: la cámara puede entregar otros
# valores. CameraManager consulta y reporta siempre los valores reales.

CAMERA_INDEX: int = 0                      # 0 = primera cámara del sistema
CAMERA_WIDTH: int = 1280                   # ancho solicitado (px)
CAMERA_HEIGHT: int = 720                   # alto solicitado (px)
CAMERA_FPS: int = 30                       # FPS solicitados

# Backend de captura de OpenCV en Windows:
#   "DSHOW" = DirectShow (rápido de abrir, compatible con la mayoría de webcams)
#   "MSMF"  = Media Foundation (API moderna de Windows)
#   "ANY"   = que OpenCV elija automáticamente
CAMERA_BACKEND: str = "DSHOW"
CAMERA_FALLBACK_BACKENDS: tuple[str, ...] = ("MSMF", "ANY")  # se prueban en orden si falla el principal

# Códec solicitado a la cámara. "MJPG" permite 720p a 30 FPS en muchas webcams
# USB con DirectShow; usar None para no solicitar ninguno.
CAMERA_FOURCC: str | None = "MJPG"

# Lecturas fallidas consecutivas antes de considerar la cámara desconectada.
CAMERA_MAX_READ_FAILURES: int = 30

CAPTURE_FORMAT: str = "jpg"                # formato de las capturas
CAPTURE_JPEG_QUALITY: int = 95             # calidad JPG (0-100)
CAPTURE_PREFIX: str = "captura"            # captura_AAAAMMDD_HHMMSS.jpg

# Región de inspección (ROI): cuadrado centrado cuyo lado es una fracción del
# lado menor del fotograma. Es cuadrada porque las taparroscas son circulares
# y la CNN usará entradas con relación de aspecto 1:1 (IMAGE_SIZE).
ROI_SIZE_RATIO: float = 0.6                # PROVISIONAL: se ajustará con el montaje físico
ROI_ENABLED_BY_DEFAULT: bool = True
