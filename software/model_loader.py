"""Carga y verificación del modelo entrenado para inferencia (Fase 7).

Archivos esperados (generados por ``python -m software.evaluate --promote``)::

    models/
    ├── modelo_taparroscas.keras   pesos y arquitectura (formato nativo de Keras)
    ├── metadata.json              entrada, preprocesamiento, umbral, estados
    ├── class_mapping.json         mapeo de clases y umbral (opcional, se contrasta)
    └── evaluation_summary.json    métricas de validación/test (opcional, se contrasta)

Reglas:
- Un modelo sin metadatos, o marcado como no entrenado, NO se usa como modelo
  operativo (``ModelNotTrainedError``).
- La resolución de entrada, el umbral, el mapeo y la estrategia de aspecto se
  obtienen del modelo y de sus metadatos, y se comprueba que sean coherentes.
- El modelo se carga con ``compile=False`` (la inferencia no necesita
  optimizador ni pérdida) y se guarda en una caché: cargar dos veces el mismo
  archivo sin cambios devuelve el mismo objeto en memoria.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from software import config
from software.preprocessing import CapROI, uses_normalized_input

# Estado registrado en los metadatos (igual a software.model.STATE_TRAINED; se
# repite aquí para no importar TensorFlow solo por validar los metadatos).
STATE_TRAINED = "entrenado"


class ModelLoadError(RuntimeError):
    """El modelo no puede usarse para inferencia (clase base)."""


class ModelNotFoundError(ModelLoadError):
    """No existe el archivo del modelo o el de sus metadatos."""


class ModelNotTrainedError(ModelLoadError):
    """Los metadatos no acreditan que el modelo esté entrenado."""


class IncompatibleModelError(ModelLoadError):
    """El modelo y sus metadatos no son coherentes con el proyecto."""


class CorruptModelError(ModelLoadError):
    """El archivo existe pero Keras no puede cargarlo."""


@dataclass
class ModelInfo:
    """Información verificada del modelo cargado."""

    model_path: str
    model_version: str
    model_name: str
    architecture_version: str | None
    input_height: int
    input_width: int
    input_channels: int
    threshold: float
    threshold_status: str | None
    class_mapping: dict[str, int]
    aspect_strategy: str
    trained: bool
    validated: bool
    model_status: str | None              # experimental / aprobado_prototipo (Fase 6)
    review_margin: float | None
    file_sha256: str
    load_time_ms: float
    evaluation_summary: dict | None = None
    warnings: list[str] = field(default_factory=list)
    preprocessing: CapROI | None = None

    @property
    def input_size(self) -> tuple[int, int]:
        """``(alto, ancho)`` que espera la red."""
        return (self.input_height, self.input_width)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        return data


@dataclass
class LoadedModel:
    model: object            # keras.Model (o un objeto invocable en las pruebas)
    info: ModelInfo


# Caché: (ruta resuelta, tamaño, fecha de modificación) -> modelo de Keras.
_CACHE: dict[tuple, object] = {}
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    """Libera los modelos en memoria (útil en pruebas o al cambiar de modelo)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _read_json(path: Path, required: bool, what: str) -> dict | None:
    if not path.is_file():
        if required:
            raise ModelNotFoundError(f"No existe {what}: {path}.")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IncompatibleModelError(f"{what} ({path.name}) está dañado o no es JSON válido: {exc}") from exc
    if not isinstance(data, dict):
        raise IncompatibleModelError(f"{what} ({path.name}) no contiene un objeto JSON.")
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_threshold(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and 0.0 < value < 1.0


class ModelLoader:
    """Verifica y carga el modelo y sus metadatos.

    Args:
        model_path: archivo ``.keras``.
        metadata_path: por defecto, ``metadata.json`` junto al modelo.
        allow_untrained: SOLO para mediciones técnicas (benchmark). Permite
            cargar una arquitectura sin entrenar; ``TaparroscaClassifier`` nunca
            entrega predicciones con un modelo así.
    """

    def __init__(self, model_path: Path | str = config.MODEL_PATH, metadata_path: Path | str | None = None,
                 allow_untrained: bool = False, use_cache: bool = True):
        self.model_path = Path(model_path)
        folder = self.model_path.parent
        self.metadata_path = Path(metadata_path) if metadata_path else folder / config.MODEL_METADATA_PATH.name
        self.class_mapping_path = folder / config.CLASS_MAPPING_PATH.name
        self.evaluation_summary_path = folder / config.EVALUATION_SUMMARY_PATH.name
        self.allow_untrained = allow_untrained
        self.use_cache = use_cache
        self._loaded: LoadedModel | None = None

    # -- Verificaciones previas (sin TensorFlow) -----------------------------

    def read_metadata(self) -> dict:
        """Lee y valida los metadatos; lanza ``ModelLoadError`` con la causa."""
        if not self.model_path.is_file():
            raise ModelNotFoundError(
                f"No existe el modelo {self.model_path}. Entrene y promueva uno con "
                "'python -m software.train' y 'python -m software.evaluate --split test --promote'."
            )
        if self.model_path.suffix != ".keras":
            raise IncompatibleModelError(f"Formato no compatible '{self.model_path.suffix}': se espera .keras.")
        meta = _read_json(self.metadata_path, required=not self.allow_untrained, what="los metadatos del modelo")
        if meta is None:
            return {}
        trained = bool(meta.get("trained")) and STATE_TRAINED in meta.get("states", [])
        if not trained and not self.allow_untrained:
            raise ModelNotTrainedError(
                "Los metadatos indican que el modelo NO está entrenado: no puede usarse para clasificar."
            )
        mapping = meta.get("class_mapping")
        if mapping != config.CLASS_MAPPING:
            raise IncompatibleModelError(
                f"Mapeo de clases incompatible {mapping}; el proyecto usa {config.CLASS_MAPPING}."
            )
        if not _valid_threshold(meta.get("decision_threshold")):
            raise IncompatibleModelError(f"Umbral inválido en metadatos: {meta.get('decision_threshold')!r}.")
        if meta.get("model_file") and meta["model_file"] != self.model_path.name:
            raise IncompatibleModelError(
                f"Los metadatos describen '{meta['model_file']}', no '{self.model_path.name}'."
            )
        strategy = meta.get("preprocessing", {}).get("aspect_strategy", config.ASPECT_STRATEGY)
        if strategy not in ("pad", "crop"):
            raise IncompatibleModelError(f"Estrategia de aspecto desconocida en metadatos: {strategy!r}.")
        margin = meta.get("review_margin")
        if margin is not None and not (_valid_threshold(margin) and margin < 0.5):
            raise IncompatibleModelError(f"review_margin inválido en metadatos: {margin!r}.")
        return meta

    def _check_companions(self, meta: dict) -> dict | None:
        """Contrasta ``class_mapping.json`` y ``evaluation_summary.json`` con los metadatos."""
        threshold = meta.get("decision_threshold")
        mapping_file = _read_json(self.class_mapping_path, required=False, what="class_mapping.json")
        if mapping_file is not None:
            if mapping_file.get("class_mapping") != config.CLASS_MAPPING:
                raise IncompatibleModelError("class_mapping.json no coincide con el mapeo del proyecto.")
            if "threshold" in mapping_file and mapping_file["threshold"] != threshold:
                raise IncompatibleModelError(
                    f"Umbral contradictorio: metadata.json={threshold}, class_mapping.json={mapping_file['threshold']}."
                )
        summary = _read_json(self.evaluation_summary_path, required=False, what="evaluation_summary.json")
        if summary is not None:
            if "threshold" in summary and summary["threshold"] != threshold:
                raise IncompatibleModelError(
                    f"Umbral contradictorio: metadata.json={threshold}, evaluation_summary.json={summary['threshold']}."
                )
            if meta.get("experiment_id") and summary.get("experiment_id") not in (None, meta["experiment_id"]):
                raise IncompatibleModelError("evaluation_summary.json pertenece a otro experimento.")
        return summary

    # -- Carga ---------------------------------------------------------------

    def _load_keras(self):
        import keras  # importación diferida: importar este módulo no carga TensorFlow

        stat = self.model_path.stat()
        key = (str(self.model_path.resolve()), stat.st_size, stat.st_mtime_ns)
        with _CACHE_LOCK:
            if self.use_cache and key in _CACHE:
                return _CACHE[key]
            try:
                model = keras.models.load_model(self.model_path, compile=False)
            except MemoryError as exc:
                raise ModelLoadError("Memoria insuficiente para cargar el modelo.") from exc
            except Exception as exc:  # Keras lanza tipos variados (ValueError, OSError, zipfile...)
                raise CorruptModelError(
                    f"No se pudo cargar {self.model_path.name}: archivo dañado o incompatible ({exc})."
                ) from exc
            if self.use_cache:
                _CACHE[key] = model
            return model

    @staticmethod
    def check_architecture(model, meta: dict) -> tuple[int, int, int]:
        """Verifica entrada ``(None, alto, ancho, 3)``, salida ``(None, 1)`` sigmoide y la capa Rescaling."""
        in_shape = tuple(getattr(model, "input_shape", ()) or ())
        if len(in_shape) != 4 or in_shape[-1] != 3 or any(d is None or d <= 0 for d in in_shape[1:]):
            raise IncompatibleModelError(f"Entrada del modelo no compatible {in_shape}: se espera (None, alto, ancho, 3).")
        out_shape = tuple(getattr(model, "output_shape", ()) or ())
        if out_shape[1:] != (1,):
            raise IncompatibleModelError(f"Salida del modelo no compatible {out_shape}: se espera (None, 1).")
        layers = getattr(model, "layers", [])
        activation = getattr(getattr(layers[-1], "activation", None), "__name__", None) if layers else None
        if activation != "sigmoid":
            raise IncompatibleModelError(f"La última capa usa '{activation}'; se espera sigmoide.")
        try:
            preprocessing = CapROI.from_metadata(meta.get("preprocessing", {}))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise IncompatibleModelError("El perfil de preprocesamiento CLAHE es inválido.") from exc
        normalized = uses_normalized_input(model)
        if normalized != (preprocessing is not None):
            raise IncompatibleModelError("El perfil de preprocesamiento no coincide con la entrada del modelo.")
        has_rescaling = any(type(layer).__name__ == "Rescaling" for layer in layers)
        if normalized and has_rescaling:
            raise IncompatibleModelError("La entrada CLAHE ya está normalizada; el modelo contiene Rescaling.")
        if not normalized and not has_rescaling:
            raise IncompatibleModelError(
                "El modelo no contiene la capa Rescaling: el preprocesamiento del proyecto no normaliza fuera del modelo."
            )
        h, w, c = (int(d) for d in in_shape[1:])
        expected = meta.get("input")
        if expected and (expected.get("height"), expected.get("width"), expected.get("channels")) != (h, w, c):
            raise IncompatibleModelError(
                f"Los metadatos describen la entrada {expected}, pero el modelo espera {h}x{w}x{c}."
            )
        return h, w, c

    def load(self) -> LoadedModel:
        """Carga (una sola vez) y verifica el modelo. Lanza ``ModelLoadError`` si no es utilizable."""
        if self._loaded is not None:
            return self._loaded
        start = time.perf_counter()
        meta = self.read_metadata()
        summary = self._check_companions(meta) if meta else None
        model = self._load_keras()
        h, w, c = self.check_architecture(model, meta)
        load_ms = (time.perf_counter() - start) * 1000.0

        warnings = []
        threshold_status = meta.get("threshold_status")
        if not meta.get("experiment_id") or "provisional" in str(threshold_status):
            warnings.append("El umbral no proviene de una optimización con validación (Fase 6).")
        status = meta.get("model_status")
        if status and status != "aprobado_prototipo":
            warnings.append(f"Estado del modelo: {status}. No cumple los criterios provisionales de la Fase 6.")
        trained = bool(meta.get("trained"))
        if not trained:
            warnings.append("MODELO SIN ENTRENAR: solo apto para mediciones técnicas, no para clasificar.")

        info = ModelInfo(
            model_path=str(self.model_path),
            model_version=meta.get("experiment_id") or f"{meta.get('model_name', config.MODEL_NAME)}"
                          f"-arq{meta.get('architecture_version', '?')}-sin-experimento",
            model_name=meta.get("model_name", config.MODEL_NAME),
            architecture_version=meta.get("architecture_version"),
            input_height=h, input_width=w, input_channels=c,
            threshold=float(meta.get("decision_threshold", config.DECISION_THRESHOLD)),
            threshold_status=threshold_status,
            class_mapping=dict(meta.get("class_mapping", config.CLASS_MAPPING)),
            aspect_strategy=meta.get("preprocessing", {}).get("aspect_strategy", config.ASPECT_STRATEGY),
            trained=trained,
            validated=bool(meta.get("validated")),
            model_status=status,
            review_margin=meta.get("review_margin"),
            file_sha256=_sha256(self.model_path),
            load_time_ms=load_ms,
            evaluation_summary=summary,
            warnings=warnings,
            preprocessing=CapROI.from_metadata(meta.get("preprocessing", {})),
        )
        self._loaded = LoadedModel(model=model, info=info)
        return self._loaded
