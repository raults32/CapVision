"""Motor de inferencia: clasificación de una imagen individual (Fase 7).

Uso típico::

    from software.predict import TaparroscaClassifier

    classifier = TaparroscaClassifier(model_path="models/modelo_taparroscas.keras")
    result = classifier.predict_image("captura.jpg")
    print(result.status, result.approved, result.score_good)

Contrato de la salida de la CNN: un score sigmoide ``s`` en [0, 1] asociado a
la clase BUENA (clase 1 de ``config.CLASS_MAPPING``)::

    s >= umbral  -> 1 = buena (APROBADA, approved=True)
    s <  umbral  -> 0 = mala  (NO_APROBADA, approved=False)

El umbral es el seleccionado con validación en la Fase 6 y guardado en los
metadatos del modelo; aquí no se elige ninguno nuevo.

Preprocesamiento: el MISMO del entrenamiento. La lectura usa
``dataset_manager.read_image`` (decodificación ``IMREAD_COLOR``) y la
transformación ``image_processing.prepare_for_model``, igual que
``data_pipeline.load_image``. No hay aumento de datos y no se divide entre 255
(la capa ``Rescaling`` del modelo normaliza una sola vez).

Importar este módulo no carga TensorFlow ni el modelo: el modelo se carga en la
primera predicción (o con ``load()``) y se reutiliza.
"""

from __future__ import annotations

import math
import time
from decimal import Decimal
from pathlib import Path

import numpy as np

from software import config
from software import image_processing as ip
from software.dataset_manager import read_image
from software.model_loader import LoadedModel, ModelInfo, ModelLoadError, ModelLoader
from software.prediction_result import PredictionResult, error_result, prediction_result
from software.preprocessing import preprocess_cap_image


class ImageValidationError(ValueError):
    """La imagen no cumple las condiciones para clasificarse."""


class InferenceError(RuntimeError):
    """La red no produjo una salida válida."""


# ---------------------------------------------------------------------------
# Interpretación de la salida (compatible con la Fase 5)
# ---------------------------------------------------------------------------

def interpret_probability(probability: float, threshold: float = config.DECISION_THRESHOLD) -> dict:
    """Convierte el score sigmoide en una decisión binaria.

    ``confidence`` es el score de la clase elegida (``s`` o ``1 - s``). NO es
    una certeza calibrada: un 0.95 no garantiza un 95 % de aciertos.
    """
    p = float(probability)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"Probabilidad inválida {probability}: debe ser finita y estar en [0, 1].")
    if not 0.0 < threshold < 1.0:
        raise ValueError("El umbral debe estar en (0, 1).")
    label = 1 if p >= threshold else 0
    return {
        "probability_good": p,
        "label": label,
        "class": config.LABEL_TO_CLASS[label],
        "approved": label == 1,
        "confidence": p if label == 1 else 1.0 - p,
        "threshold": threshold,
    }


def validate_score(raw) -> float:
    """Comprueba que la salida de la red sea un único número finito en [0, 1]."""
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InferenceError(f"La salida del modelo no es numérica ({exc}).") from exc
    if arr.shape not in ((1, 1), (1,), ()):
        raise InferenceError(f"Forma de salida inesperada {arr.shape}: se espera (1, 1).")
    score = float(arr.reshape(-1)[0])
    if not math.isfinite(score):
        raise InferenceError(f"La salida del modelo no es finita ({score}).")
    if not 0.0 <= score <= 1.0:
        raise InferenceError(f"La salida del modelo ({score}) está fuera de [0, 1].")
    return score


# ---------------------------------------------------------------------------
# Validación de imágenes
# ---------------------------------------------------------------------------

def read_image_file(path: Path | str) -> np.ndarray:
    """Valida y decodifica un archivo de imagen (BGR ``uint8``), como en el entrenamiento.

    Escala de grises -> se replica en 3 canales; PNG con transparencia -> se
    descarta el canal alfa (``IMREAD_COLOR``), igual que al leer el dataset.
    """
    path = Path(path)
    if not path.exists():
        raise ImageValidationError(f"No existe el archivo: {path}")
    if not path.is_file():
        raise ImageValidationError(f"La ruta no es un archivo: {path}")
    if path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Formato no compatible '{path.suffix}'. Formatos admitidos: {', '.join(config.IMAGE_EXTENSIONS)}."
        )
    if path.stat().st_size == 0:
        raise ImageValidationError(f"El archivo está vacío: {path.name}")
    image = read_image(path)
    if image is None:
        raise ImageValidationError(f"No se pudo decodificar la imagen (dañada o formato no soportado): {path.name}")
    return image


def validate_array(image: object, min_side: int = config.INFERENCE_MIN_SIDE) -> tuple[np.ndarray, list[str]]:
    """Valida una matriz NumPy (gris, BGR o BGRA) y devuelve ``(imagen, advertencias)``."""
    if image is None:
        raise ImageValidationError("No se recibió ninguna imagen (None).")
    if not isinstance(image, np.ndarray):
        raise ImageValidationError(f"Se esperaba una matriz NumPy y se recibió {type(image).__name__}.")
    if image.size == 0:
        raise ImageValidationError("La imagen está vacía (sin píxeles).")
    if np.issubdtype(image.dtype, np.floating) and not np.all(np.isfinite(image)):
        raise ImageValidationError("La imagen contiene valores inválidos (NaN o infinito).")
    if image.dtype != np.uint8:
        raise ImageValidationError(
            f"Tipo de dato no soportado {image.dtype}: se espera uint8 (0-255), como en el entrenamiento."
        )
    if not ip.is_valid_image(image):
        raise ImageValidationError(f"Canales no compatibles: forma {image.shape}. Se admite gris, BGR o BGRA.")
    h, w = image.shape[:2]
    if min(h, w) < min_side:
        raise ImageValidationError(f"Resolución insuficiente {w}x{h}: el lado menor debe ser ≥ {min_side} px.")
    warnings = []
    if image.ndim == 3 and image.shape[2] == 4 and image[:, :, 3].min() < 255:
        warnings.append("La imagen tiene transparencia: se descarta el canal alfa, como en el entrenamiento.")
    if int(image.max()) == int(image.min()):
        warnings.append("La imagen es uniforme (un solo valor): posiblemente no contiene una taparrosca.")
    return image, warnings


def quality_warnings(image: np.ndarray) -> list[str]:
    """Advertencias de iluminación y enfoque (umbrales de la Fase 4). No son defectos de la tapa."""
    from software.dataset_validator import blur_score, brightness

    warnings = []
    level = brightness(image)
    if level < config.BRIGHTNESS_MIN:
        warnings.append(f"Imagen posiblemente subexpuesta (brillo {level:.0f} < {config.BRIGHTNESS_MIN:.0f}).")
    elif level > config.BRIGHTNESS_MAX:
        warnings.append(f"Imagen posiblemente sobreexpuesta (brillo {level:.0f} > {config.BRIGHTNESS_MAX:.0f}).")
    sharpness = blur_score(image)
    if sharpness < config.BLUR_THRESHOLD:
        warnings.append(f"Imagen posiblemente desenfocada (nitidez {sharpness:.0f} < {config.BLUR_THRESHOLD:.0f}).")
    return warnings


# ---------------------------------------------------------------------------
# Clasificador
# ---------------------------------------------------------------------------

class TaparroscaClassifier:
    """Clasificador reutilizable de taparroscas a partir de imágenes.

    El modelo se carga una sola vez (de forma diferida) y se reutiliza. Los
    métodos ``predict_*`` nunca lanzan excepciones por problemas de la imagen o
    del modelo: devuelven un ``PredictionResult`` con el estado correspondiente.

    Args:
        model_path: archivo ``.keras`` del modelo promovido.
        metadata_path: por defecto, ``metadata.json`` junto al modelo.
        review_margin: zona de incertidumbre alrededor del umbral. ``None``
            usa la de los metadatos o ``config.REVIEW_MARGIN`` (desactivada).
            Solo debe activarse si la validación lo justifica.
        check_quality: añade advertencias de brillo y enfoque.
        allow_untrained: solo para mediciones técnicas (benchmark). Con un
            modelo sin entrenar, ``predict_*`` devuelve MODELO_NO_DISPONIBLE.
    """

    def __init__(self, model_path: Path | str = config.MODEL_PATH, metadata_path: Path | str | None = None,
                 review_margin: float | None = None, check_quality: bool = config.INFERENCE_QUALITY_CHECKS,
                 allow_untrained: bool = False, defect_threshold: float | None = None):
        if review_margin is not None and not 0.0 < review_margin < 0.5:
            raise ValueError("review_margin debe estar en (0, 0.5).")
        self.model_path = Path(model_path)
        self.loader = ModelLoader(self.model_path, metadata_path, allow_untrained=allow_untrained)
        self._review_margin = review_margin
        self.check_quality = check_quality
        self._defect_threshold = defect_threshold
        self._loaded: LoadedModel | None = None

    # -- Modelo --------------------------------------------------------------

    def load(self) -> ModelInfo:
        """Carga y verifica el modelo (solo la primera vez). Lanza ``ModelLoadError``."""
        if self._loaded is None:
            self._loaded = self.loader.load()
        return self._loaded.info

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    @property
    def model_info(self) -> ModelInfo:
        return self.load()

    @property
    def review_margin(self) -> float | None:
        if self._review_margin is not None:
            return self._review_margin
        info = self.load()
        return info.review_margin if info.review_margin is not None else config.REVIEW_MARGIN

    def info(self) -> dict:
        """Información del modelo para mostrar o registrar."""
        data = self.load().to_dict()
        data["review_margin_in_use"] = self.review_margin
        return data

    # -- Pasos de la inferencia ----------------------------------------------

    def prepare_input(self, image: np.ndarray, roi: ip.Rect | None = None,
                      cap_box: ip.Rect | None = None) -> np.ndarray:
        """Imagen BGR validada -> lote ``(1, alto, ancho, 3)`` ``float32`` en [0, 255].

        Es exactamente la transformación de ``data_pipeline.make_dataset``:
        ``prepare_for_model`` (ROI, cuadrado, redimensionado, BGR->RGB) y
        conversión a ``float32`` sin normalizar.
        """
        info = self.load()
        if info.preprocessing is not None:
            rgb = preprocess_cap_image(image, size=info.input_size, crop=info.preprocessing, roi=roi,
                                       cap_box=cap_box)
        else:
            rgb = ip.prepare_for_model(image, roi, info.input_size, info.aspect_strategy)
        return np.expand_dims(rgb.astype(np.float32), axis=0)

    def predict_score(self, batch: np.ndarray) -> float:
        """Propagación hacia adelante en modo inferencia (dropout apagado).

        ``predict_on_batch`` ejecuta la red con ``training=False`` y sin
        calcular gradientes: no se modifica ningún peso. Es la vía más rápida
        para una sola imagen (medido: ≈7 ms frente a ≈22 ms de ``model(x)``).
        Lanza ``InferenceError`` si la salida no es válida.
        """
        self.load()
        model = self._loaded.model
        try:
            if hasattr(model, "predict_on_batch"):
                raw = model.predict_on_batch(batch)
            else:
                raw = model(batch, training=False)
        except MemoryError as exc:
            raise InferenceError("Recursos insuficientes (memoria) durante la inferencia.") from exc
        except Exception as exc:  # errores de TensorFlow (p. ej. ResourceExhaustedError, forma inválida)
            raise InferenceError(f"Error durante la inferencia: {exc}") from exc
        raw = raw.numpy() if hasattr(raw, "numpy") else raw
        return validate_score(raw)

    @property
    def decision_threshold(self) -> float:
        info = self.load()
        if info.preprocessing is None or self._defect_threshold is None:
            return info.threshold
        # El comparador histórico es P(buena) >= límite. El siguiente flotante
        # representa P(buena) > complemento, con el empate a favor de defecto.
        cutoff = float(1 - Decimal(str(self._defect_threshold)))
        return min(1.0, math.nextafter(cutoff, math.inf))

    def interpret(self, score: float, **extra) -> PredictionResult:
        """Convierte un score válido en un ``PredictionResult`` con el umbral del modelo."""
        info = self.load()
        return prediction_result(score, self.decision_threshold, self.review_margin,
                                 model_path=info.model_path, model_version=info.model_version, **extra)

    # -- API pública ---------------------------------------------------------

    def predict_image(self, path: Path | str, roi: ip.Rect | None = None) -> PredictionResult:
        """Clasifica una imagen desde una ruta (admite espacios y acentos en Windows)."""
        start = time.perf_counter()
        try:
            self.load()       # primero el modelo: sin él ninguna imagen puede clasificarse
        except ModelLoadError as exc:
            return self._error(config.STATUS_MODEL_UNAVAILABLE, str(exc), start, image_path=str(path))
        try:
            image = read_image_file(path)
        except ImageValidationError as exc:
            return self._error(config.STATUS_INVALID_IMAGE, str(exc), start, image_path=str(path))
        except OSError as exc:
            return self._error(config.STATUS_INVALID_IMAGE, f"No se pudo leer el archivo: {exc}", start,
                               image_path=str(path))
        return self.predict_array(image, roi=roi, image_path=str(path), _start=start)

    def predict_array(self, image: np.ndarray, roi: ip.Rect | None = None, image_path: str | None = None,
                      _start: float | None = None, cap_box: ip.Rect | None = None) -> PredictionResult:
        """Clasifica una imagen ya cargada (matriz NumPy BGR/gris/BGRA ``uint8``). No la modifica."""
        start = _start if _start is not None else time.perf_counter()
        context = {"image_path": image_path}
        try:
            info = self.load()
        except ModelLoadError as exc:
            return self._error(config.STATUS_MODEL_UNAVAILABLE, str(exc), start, **context)
        context["model_path"] = info.model_path
        context["model_version"] = info.model_version
        if not info.trained:
            return self._error(config.STATUS_MODEL_UNAVAILABLE,
                               "El modelo no está entrenado: no se entregan clasificaciones.", start, **context)
        try:
            image, warnings = validate_array(image)
        except ImageValidationError as exc:
            return self._error(config.STATUS_INVALID_IMAGE, str(exc), start, **context)
        context.update(image_height=int(image.shape[0]), image_width=int(image.shape[1]))
        if min(image.shape[:2]) < min(info.input_size):
            warnings.append(f"La imagen es menor que la entrada de la red ({info.input_width}x{info.input_height}) "
                            "y se ampliará.")
        if self.check_quality:
            warnings += quality_warnings(image)
        warnings += info.warnings

        t0 = time.perf_counter()
        try:
            batch = self.prepare_input(image, roi, cap_box)
        except (ip.ImageError, ValueError) as exc:
            return self._error(config.STATUS_INVALID_IMAGE, f"No se pudo preprocesar la imagen: {exc}", start,
                               warnings=warnings, **context)
        t1 = time.perf_counter()
        try:
            score = self.predict_score(batch)
        except InferenceError as exc:
            return self._error(config.STATUS_INFERENCE_ERROR, str(exc), start, warnings=warnings,
                               preprocessing_time_ms=(t1 - t0) * 1000.0, **context)
        t2 = time.perf_counter()
        result = self.interpret(
            score,
            image_path=image_path,
            image_width=context["image_width"], image_height=context["image_height"],
            preprocessing_time_ms=(t1 - t0) * 1000.0,
            inference_time_ms=(t2 - t1) * 1000.0,
            total_processing_time_ms=(t2 - start) * 1000.0,
            warnings=warnings,
        )
        if result.status == config.STATUS_REVIEW:
            result.warnings.append(f"Score a menos de {self.review_margin} del umbral: requiere revisión humana.")
        return result

    @staticmethod
    def _error(status: str, message: str, start: float, **extra) -> PredictionResult:
        extra.setdefault("total_processing_time_ms", (time.perf_counter() - start) * 1000.0)
        return error_result(status, message, **extra)


def main() -> None:
    """Atajo: ``python -m software.predict --image ruta`` equivale a ``scripts.classify_image``."""
    from scripts.classify_image import main as classify_main

    raise SystemExit(classify_main())


if __name__ == "__main__":
    main()
