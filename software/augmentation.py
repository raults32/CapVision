"""Aumento de datos (data augmentation) con capas de Keras.

Reglas del proyecto:
- Se aplica SOLO al conjunto de entrenamiento, dentro del pipeline ``tf.data``
  (``data_pipeline.make_dataset(..., augment=True)``) con ``training=True``.
- Validación, prueba e inferencia NUNCA pasan por estas capas.
- Las transformaciones son suaves: simulan variaciones reales de colocación e
  iluminación (pequeño giro, desplazamiento, acercamiento, brillo, contraste)
  sin ocultar ni fabricar defectos. Por eso:
  * no hay recortes agresivos (un recorte podría eliminar una grieta del borde),
  * no hay ruido, desenfoque ni borrado de regiones (podrían parecer defectos),
  * los espejos están desactivados por defecto: una tapa reflejada tiene el
    texto/logotipo invertido, algo que la cámara nunca verá.
- La etiqueta no cambia: todas las transformaciones conservan la clase.

Las imágenes entran como ``float32`` en [0, 255] (aún sin normalizar), por eso
``RandomBrightness`` y ``RandomContrast`` usan ``value_range=(0, 255)``.
"""

from __future__ import annotations

import keras

from software import config


def build_augmentation(
    rotation: float = config.AUG_ROTATION,
    translation: float = config.AUG_TRANSLATION,
    zoom: float = config.AUG_ZOOM,
    brightness: float = config.AUG_BRIGHTNESS,
    contrast: float = config.AUG_CONTRAST,
    horizontal_flip: bool = config.AUG_HORIZONTAL_FLIP,
    vertical_flip: bool = config.AUG_VERTICAL_FLIP,
    seed: int | None = config.RANDOM_SEED,
    fill_mode: str = "reflect",
    normalized_input: bool = False,
) -> keras.Sequential:
    """Crea el bloque de aumento. Un parámetro en 0 desactiva esa transformación.

    Args:
        rotation: fracción de vuelta completa (0.04 ≈ ±14°).
        translation: fracción del alto/ancho (0.05 = ±5 %).
        zoom: fracción de acercamiento/alejamiento (0.1 = ±10 %).
        brightness: fracción del rango 0-255 (0.1 = ±25 niveles aprox.).
        contrast: fracción de cambio de contraste (0.1 = ±10 %).
    """
    # AUMENTO DE DATOS del modelo actual (entrada CLAHE + Sobel): variaciones al azar
    # de cada foto de entrenamiento para que la red no memorice. Nunca se usa en
    # validación, en el examen ni en la cámara en vivo.
    if normalized_input:
        import os
        if os.getenv("TAPAVISION_STRONG_AUG", "0").strip().lower() in ("1", "true", "si", "sí", "yes"):
            layers = [
                keras.layers.RandomFlip("horizontal", seed=seed, name="aug_espejo"),
                keras.layers.RandomTranslation(0.06, 0.08, fill_mode=fill_mode, seed=seed, name="aug_traslacion"),
                keras.layers.RandomZoom((-0.20, 0.08), fill_mode=fill_mode, seed=seed, name="aug_zoom"),
                keras.layers.RandomBrightness(0.10, value_range=(0, 1), seed=seed, name="aug_brillo"),
                keras.layers.RandomContrast(0.12, value_range=(0, 1), seed=seed, name="aug_contraste"),
            ]
            return keras.Sequential(layers, name="aumento_datos")
        layers = [
            keras.layers.RandomFlip("horizontal", seed=seed, name="aug_espejo"),
            keras.layers.RandomTranslation(0, 0.10, fill_mode=fill_mode, seed=seed, name="aug_traslacion"),
            keras.layers.RandomBrightness(0.08, value_range=(0, 1), seed=seed, name="aug_brillo"),
            keras.layers.RandomContrast(0.08, value_range=(0, 1), seed=seed, name="aug_contraste"),
        ]
        return keras.Sequential(layers, name="aumento_datos")
    for nombre, valor, maximo in (
        ("rotation", rotation, 0.25), ("translation", translation, 0.3), ("zoom", zoom, 0.5),
        ("brightness", brightness, 0.5), ("contrast", contrast, 0.5),
    ):
        if not 0.0 <= valor <= maximo:
            raise ValueError(f"{nombre}={valor} fuera del rango permitido [0, {maximo}] (aumento demasiado agresivo).")

    layers: list[keras.layers.Layer] = []
    if horizontal_flip or vertical_flip:
        mode = "horizontal_and_vertical" if horizontal_flip and vertical_flip else (
            "horizontal" if horizontal_flip else "vertical")
        layers.append(keras.layers.RandomFlip(mode, seed=seed, name="aug_espejo"))
    if rotation > 0:
        layers.append(keras.layers.RandomRotation(rotation, fill_mode=fill_mode, seed=seed, name="aug_rotacion"))
    if translation > 0:
        layers.append(keras.layers.RandomTranslation(
            translation, translation, fill_mode=fill_mode, seed=seed, name="aug_traslacion"))
    if zoom > 0:
        layers.append(keras.layers.RandomZoom((-zoom, zoom), fill_mode=fill_mode, seed=seed, name="aug_zoom"))
    if brightness > 0:
        layers.append(keras.layers.RandomBrightness(brightness, value_range=(0, 255), seed=seed, name="aug_brillo"))
    if contrast > 0:
        layers.append(keras.layers.RandomContrast(contrast, value_range=(0, 255), seed=seed, name="aug_contraste"))
    return keras.Sequential(layers, name="aumento_datos")


def describe_augmentation(block: keras.Sequential) -> list[str]:
    """Lista legible de las capas activas (para reportes y metadatos)."""
    return [layer.name for layer in block.layers]
