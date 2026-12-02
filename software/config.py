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
    REPORTS_DIR / "model",   # reportes de la CNN (Fase 5)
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

IMAGE_WIDTH: int = 128                     # entrada de la CNN (Fase 5); configurable
IMAGE_HEIGHT: int = 128
IMAGE_CHANNELS: int = 3                    # imágenes a color (RGB)
IMAGE_SIZE: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH)   # (alto, ancho), derivado
BATCH_SIZE: int = 32                       # PROVISIONAL
EPOCHS: int = 30                           # PROVISIONAL: máximo; EarlyStopping puede detener antes
LEARNING_RATE: float = 0.001               # PROVISIONAL: tasa de aprendizaje de Adam
DROPOUT_RATE: float = 0.3                  # PROVISIONAL
RANDOM_SEED: int = 42                      # reproducibilidad (división, mezcla, pesos iniciales)
SPLIT_RATIOS: dict[str, float] = {         # PROVISIONAL: propuesta 70/15/15 del README
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
# Umbral de decisión: probabilidad >= umbral -> "buenas" (1). PROVISIONAL: se
# ajustará en la Fase 6 usando SOLO el conjunto de validación (nunca test).
DECISION_THRESHOLD: float = 0.5
CONFIDENCE_THRESHOLD: float = DECISION_THRESHOLD   # alias de compatibilidad (Fases 2-4)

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
MIN_IMAGE_WIDTH: int = 224                 # PROVISIONAL: margen sobre la entrada de la CNN (128 px)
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

# ---------------------------------------------------------------------------
# Red neuronal convolucional (Fase 5)
# ---------------------------------------------------------------------------

# Manifiestos de la división (generados en la Fase 4; no se crean otros).
TRAIN_SPLIT_PATH: Path = SPLITS_DIR / "train.csv"
VALIDATION_SPLIT_PATH: Path = SPLITS_DIR / "validation.csv"
TEST_SPLIT_PATH: Path = SPLITS_DIR / "test.csv"

# Modelo. MODEL_PATH es el nombre reservado para el modelo PROMOVIDO (entrenado
# y evaluado; formato nativo .keras). Un modelo sin entrenar nunca usa ese nombre.
MODEL_NAME: str = "taparroscas_cnn"
MODEL_ARCHITECTURE_VERSION: str = "1.0"
MODEL_PATH: Path = MODELS_DIR / "modelo_taparroscas.keras"
MODEL_METADATA_PATH: Path = MODELS_DIR / "metadata.json"
CLASS_MAPPING_PATH: Path = MODELS_DIR / "class_mapping.json"
EVALUATION_SUMMARY_PATH: Path = MODELS_DIR / "evaluation_summary.json"
MODEL_VERSIONS_DIR: Path = MODELS_DIR / "versions"       # modelos promovidos anteriores (fuera de Git)

# Experimentos de entrenamiento (Fase 6): una carpeta por corrida, fuera de Git.
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"

# Reportes del modelo y del entrenamiento.
REPORTS_PATH: Path = REPORTS_DIR
MODEL_REPORTS_DIR: Path = REPORTS_DIR / "model"
TRAINING_REPORTS_DIR: Path = REPORTS_DIR / "training"

# Arquitectura (valores de la Fase 5; se pueden pasar otros a build_model).
CONV_FILTERS: tuple[int, ...] = (32, 64, 128)
DENSE_UNITS: int = 64

# Preprocesamiento: cómo llevar una imagen no cuadrada a la entrada cuadrada
# sin deformarla (cuando no hay ROI registrada):
#   "pad"  = rellenar con negro hasta hacerla cuadrada (no se pierde información)
#   "crop" = recortar el cuadrado central (se pierden los bordes laterales)
ASPECT_STRATEGY: str = "pad"

# Aumento de datos (solo entrenamiento). Fracciones relativas, ver augmentation.py.
AUGMENTATION_ENABLED: bool = True
AUG_ROTATION: float = 0.04        # fracción de vuelta: 0.04 * 360° ≈ ±14°
AUG_TRANSLATION: float = 0.05     # ±5 % del alto/ancho
AUG_ZOOM: float = 0.10            # ±10 %
AUG_BRIGHTNESS: float = 0.10      # ±10 % del rango 0-255
AUG_CONTRAST: float = 0.10        # ±10 %
AUG_HORIZONTAL_FLIP: bool = False  # desactivado: el espejo invierte textos/logotipos impresos
AUG_VERTICAL_FLIP: bool = False

# Callbacks del entrenamiento (Fase 6). Todos monitorean val_loss (nunca test).
EARLY_STOPPING_PATIENCE: int = 7
REDUCE_LR_PATIENCE: int = 3
REDUCE_LR_FACTOR: float = 0.5
MIN_LEARNING_RATE: float = 1e-6
USE_TENSORBOARD: bool = True      # registros locales en experiments/<run>/logs
USE_CLASS_WEIGHT: bool = True     # pesos calculados SOLO con train

# Optimización del umbral (Fase 6), SOLO con el conjunto de validación.
THRESHOLD_STEP: float = 0.01
# Criterio por defecto: entre los umbrales cuya tasa de defectuosas aprobadas
# (FP / (FP + TN)) no supere MAX_DEFECT_APPROVAL_RATE, elegir el que rechace
# menos buenas. Alternativas: "youden" (máx. recall + especificidad - 1), "f1".
THRESHOLD_CRITERION: str = "max_fpr"
MAX_DEFECT_APPROVAL_RATE: float = 0.05     # PROVISIONAL: decisión del proyecto, no garantía
MIN_GOOD_RECALL: float = 0.50              # si el umbral elegido aprueba menos buenas, se advierte
NEAR_THRESHOLD_MARGIN: float = 0.10        # |score - umbral| menor = caso dudoso

# Criterios PROVISIONALES para promover un modelo de "experimental" a
# "aprobado_prototipo" (nunca implica aptitud industrial).
PROMOTION_MIN_TEST_CAPS_PER_CLASS: int = SPLIT_RECOMMENDED_GROUPS_PER_CLASS
PROMOTION_MAX_DEFECT_APPROVAL_RATE: float = MAX_DEFECT_APPROVAL_RATE
PROMOTION_MIN_GOOD_RECALL: float = 0.80

# ---------------------------------------------------------------------------
# Inferencia y clasificación individual (Fase 7)
# ---------------------------------------------------------------------------
# La resolución de entrada, el mapeo de clases, la estrategia de aspecto y el
# umbral NO se configuran aquí: se leen del modelo promovido y de sus metadatos
# (models/metadata.json). Así la inferencia no puede contradecir al entrenamiento.

# Estados de inspección. Solo los tres primeros son predicciones del modelo;
# los demás son problemas operativos (la decisión es no aprobar, pero NO se
# cuentan como defectos confirmados).
STATUS_APPROVED: str = "APROBADA"
STATUS_REJECTED: str = "NO_APROBADA"
STATUS_REVIEW: str = "REQUIERE_REVISION"
STATUS_INVALID_IMAGE: str = "IMAGEN_INVALIDA"
STATUS_MODEL_UNAVAILABLE: str = "MODELO_NO_DISPONIBLE"
STATUS_INFERENCE_ERROR: str = "ERROR_DE_INFERENCIA"
PREDICTION_STATUSES: tuple[str, ...] = (STATUS_APPROVED, STATUS_REJECTED, STATUS_REVIEW)
OPERATIONAL_ERROR_STATUSES: tuple[str, ...] = (
    STATUS_INVALID_IMAGE, STATUS_MODEL_UNAVAILABLE, STATUS_INFERENCE_ERROR,
)

# Zona de incertidumbre: |score - umbral| < margen -> REQUIERE_REVISION.
# DESACTIVADA (None) por defecto: solo debe activarse si los resultados de
# validación de la Fase 6 lo justifican (p. ej. errores concentrados cerca del
# umbral). Los metadatos del modelo pueden definirla con "review_margin".
REVIEW_MARGIN: float | None = None

# Validación de imágenes en inferencia. Por debajo de este lado mínimo la
# imagen se rechaza; por debajo de la entrada de la red solo se advierte.
INFERENCE_MIN_SIDE: int = 32
INFERENCE_QUALITY_CHECKS: bool = True       # brillo y enfoque (umbrales de la Fase 4)

# Historial de predicciones operativas (NO son resultados de evaluación).
PREDICTIONS_DIR: Path = REPORTS_DIR / "predictions"
PREDICTIONS_CSV: Path = PREDICTIONS_DIR / "predictions.csv"
PREDICTIONS_JSONL: Path = PREDICTIONS_DIR / "predictions.jsonl"
PREDICTION_LOG_ENABLED: bool = True
BENCHMARK_DIR: Path = REPORTS_DIR / "benchmark"

# Visualización (colores BGR de OpenCV).
DISPLAY_MAX_SIDE: int = 900                 # la copia mostrada se reduce si es mayor
DISPLAY_COLORS: dict[str, tuple[int, int, int]] = {
    STATUS_APPROVED: (60, 170, 40),          # verde
    STATUS_REJECTED: (40, 40, 220),          # rojo
    STATUS_REVIEW: (0, 200, 230),            # amarillo
    "otro": (140, 140, 140),                 # gris: error o resultado no disponible
}

# Medición del rendimiento.
BENCHMARK_WARMUP: int = 5
BENCHMARK_REPETITIONS: int = 50

# ---------------------------------------------------------------------------
# Inspección en tiempo real (Fase 8)
# ---------------------------------------------------------------------------
# La cámara usa CAMERA_* (Fase 3). El umbral, la entrada y el preprocesamiento
# de la red se leen del modelo (Fase 7); aquí solo hay parámetros del video,
# de la presencia y de la estabilización. TODOS son PROVISIONALES hasta
# validarlos con el montaje físico y taparroscas reales.

SESSIONS_DIR: Path = PROJECT_ROOT / "sessions"          # una carpeta por ejecución (fuera de Git)
CALIBRATION_DIR: Path = SESSIONS_DIR / "calibration"   # fondo vacío de referencia (fuera de Git)

# Región de inspección. Por defecto es la MISMA que en la recolección del
# dataset (cuadrado centrado de lado ROI_SIZE_RATIO * lado menor), para que la
# red vea el mismo encuadre que en el entrenamiento. Los desplazamientos
# mueven el centro como fracción del ancho/alto; ROI_RECT fija (x, y, ancho, alto).
ROI_OFFSET_X: float = 0.0
ROI_OFFSET_Y: float = 0.0
ROI_RECT: tuple[int, int, int, int] | None = None

# Detección de presencia por diferencia con el fondo calibrado (OpenCV).
PRESENCE_CALIBRATION_FRAMES: int = 15      # fotogramas promediados (mediana) para el fondo
PRESENCE_CALIBRATION_MAX_NOISE: float = 12.0   # diferencia media máxima entre fotogramas de calibración
PRESENCE_ANALYSIS_SIZE: int = 200          # la ROI se reduce a este lado para analizar (rapidez)
PRESENCE_BLUR_KERNEL: int = 5              # suavizado gaussiano antes de comparar
PRESENCE_DIFF_THRESHOLD: int = 30          # diferencia de gris (0-255) para considerar un píxel "cambiado"
PRESENCE_MORPH_KERNEL: int = 5             # apertura/cierre morfológico para limpiar ruido
PRESENCE_MIN_AREA_RATIO: float = 0.04      # área mínima del objeto (fracción de la ROI) para "presente"
PRESENCE_POSSIBLE_AREA_RATIO: float = 0.01 # por encima de esto y por debajo del mínimo: "posible"
PRESENCE_MAX_AREA_RATIO: float = 0.75      # por encima: ambiguo (cambio de luz o ROI cubierta)
PRESENCE_EDGE_MARGIN: float = 0.02         # el objeto debe quedar a este margen del borde de la ROI
PRESENCE_MAX_GLOBAL_CHANGE: float = 0.60   # fracción de la ROI cambiada que indica cambio de iluminación

# Estabilización de presencia (histéresis por fotogramas Y por tiempo real).
PRESENCE_FRAMES_ON: int = 5                # fotogramas seguidos "presente" para iniciar una inspección
PRESENCE_FRAMES_OFF: int = 5               # fotogramas seguidos "vacía" para considerar retirada
PRESENCE_MIN_ON_MS: float = 150.0          # además, tiempo mínimo presente antes de iniciar
STABILIZATION_MS: float = 300.0            # tiempo quieta antes de clasificar
STABILITY_MAX_SHIFT: float = 0.05          # movimiento máximo del centro (fracción de la ROI) para "quieta"
MIN_ABSENCE_MS: float = 300.0              # ROI vacía al menos este tiempo antes de aceptar otra tapa

# Estabilización de predicciones neuronales.
PREDICTION_WINDOW: int = 5                 # predicciones válidas por inspección
PREDICTION_STRATEGY: str = "median"        # "median", "mean", "vote" o "consecutive"
PREDICTION_MAX_SPREAD: float = 0.30        # max - min de los scores; por encima: inestable -> revisión
PREDICTION_MIN_AGREEMENT: float = 0.80     # fracción de fotogramas que deben coincidir con la decisión
INFERENCE_INTERVAL_MS: float = 50.0        # intervalo mínimo entre inferencias de una inspección
MAX_INSPECTION_MS: float = 4000.0          # tiempo máximo de una inspección -> REVIEW_REQUIRED
MAX_INVALID_FRAMES: int = 10               # fotogramas inválidos seguidos -> REVIEW_REQUIRED

# Registro.
SESSION_LOG_ENABLED: bool = True
EVIDENCE_FORMAT: str = "jpg"               # solo se guardan evidencias al pulsar C (nunca automáticamente)
