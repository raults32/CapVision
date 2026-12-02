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

# Carpetas que deben existir para que el proyecto funcione.
REQUIRED_DIRECTORIES: tuple[Path, ...] = (
    SOFTWARE_DIR,
    DATASET_DIR,
    GOOD_DIR,
    BAD_DIR,
    MODELS_DIR,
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
CAMERA_INDEX: int = 0                      # PROVISIONAL: índice de cámara para OpenCV (Fase 3)

# Extensiones de imagen aceptadas en el dataset.
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")
