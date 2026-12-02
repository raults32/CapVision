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

# Dataset (Fase 4)
METADATA_DIR: Path = DATASET_DIR / "metadata"
SPLITS_DIR: Path = DATASET_DIR / "splits"
METADATA_CSV: Path = METADATA_DIR / "images.csv"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATASET_REPORTS_DIR: Path = REPORTS_DIR / "dataset"

# Carpetas que deben existir para que el proyecto funcione.
REQUIRED_DIRECTORIES: tuple[Path, ...] = (
    SOFTWARE_DIR,
    DATASET_DIR,
    GOOD_DIR,
    BAD_DIR,
    METADATA_DIR,
    SPLITS_DIR,
    MODELS_DIR,
    CAPTURES_DIR,
    DATASET_REPORTS_DIR,
)

# ---------------------------------------------------------------------------
# Mapeo de clases (definitivo)
# ---------------------------------------------------------------------------

# Nombre de la carpeta del dataset -> etiqueta numérica.
# 1 = TRUE = taparrosca aprobada; 0 = FALSE = taparrosca no aprobada.
# El mapeo es EXPLÍCITO: nunca se deriva del orden alfabético de las carpetas
# (que pondría "buenas" = 0 y "malas" = 1).
CLASS_MAPPING: dict[str, int] = {
    "buenas": 1,
    "malas": 0,
}

# Etiqueta numérica -> nombre de la clase (útil para mostrar resultados).
LABEL_TO_CLASS: dict[int, str] = {label: name for name, label in CLASS_MAPPING.items()}

# Nombre de la clase -> carpeta de imágenes originales.
CLASS_DIRS: dict[str, Path] = {"buenas": GOOD_DIR, "malas": BAD_DIR}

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

# Extensiones de imagen aceptadas en el dataset (WEBP solo si OpenCV puede
# decodificarlo; la instalación actual sí puede).
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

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

# ---------------------------------------------------------------------------
# Dataset (Fase 4)
# ---------------------------------------------------------------------------

# Formato de las fotografías capturadas para el dataset. Se guarda siempre el
# fotograma completo; las coordenadas de la ROI se registran en los metadatos.
DATASET_CAPTURE_FORMAT: str = "jpg"
DATASET_JPEG_QUALITY: int = 95

# Valor usado cuando se desconoce la taparrosca física o el lote.
PENDING_ID: str = "pendiente"

# Tipos de defecto (metadato auxiliar; la clasificación sigue siendo binaria).
DEFECT_TYPES: dict[str, str] = {
    "perforacion": "Perforación",
    "grieta": "Grieta",
    "deformacion": "Deformación",
    "rotura": "Rotura",
    "defecto_superficial": "Defecto superficial",
    "otro": "Otro",
    "no_aplica": "No aplica",          # valor para las buenas
    "sin_determinar": "Sin determinar",
}
DEFAULT_DEFECT: dict[str, str] = {"buenas": "no_aplica", "malas": "sin_determinar"}

# Validación de imágenes: umbrales ORIENTATIVOS. Solo generan advertencias;
# ninguna imagen se elimina automáticamente.
MIN_IMAGE_WIDTH: int = 224                 # PROVISIONAL: igual a la entrada prevista de la CNN
MIN_IMAGE_HEIGHT: int = 224
BRIGHTNESS_MIN: float = 40.0               # brillo medio (0-255) por debajo = posible subexposición
BRIGHTNESS_MAX: float = 215.0              # brillo medio por encima = posible sobreexposición
BLUR_THRESHOLD: float = 100.0              # varianza del Laplaciano por debajo = posible desenfoque
QUALITY_ANALYSIS_WIDTH: int = 640          # ancho al que se reduce la imagen antes de medir enfoque
PERCEPTUAL_HASH_MAX_DISTANCE: int = 4      # bits distintos (de 64) para considerar fotos casi idénticas

# División del dataset (las proporciones están en SPLIT_RATIOS y la semilla en RANDOM_SEED).
SPLIT_MIN_GROUPS_PER_CLASS: int = 5        # por debajo se rechaza la división (no sería confiable)
SPLIT_RECOMMENDED_GROUPS_PER_CLASS: int = 20  # por debajo se advierte

# Meta orientativa de recolección (no garantiza ninguna precisión).
TARGET_IMAGES_PER_CLASS: tuple[int, int] = (200, 500)
