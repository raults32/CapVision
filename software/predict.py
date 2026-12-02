"""Inferencia sobre imágenes nuevas.

Estado: la interpretación de la salida está lista (Fase 5); la clasificación de
imágenes con un modelo entrenado corresponde a la Fase 7.

Contrato de la salida de la CNN: una probabilidad sigmoide ``p`` en [0, 1] de
que la taparrosca sea BUENA (clase 1 de ``config.CLASS_MAPPING``).

    p >= umbral  -> 1 = buenas (aprobada)
    p <  umbral  -> 0 = malas  (no aprobada)

La inferencia debe usar ``image_processing.prepare_for_model`` (el mismo
preprocesamiento del entrenamiento) y SIN aumento de datos.
"""

from __future__ import annotations

import math

from software import config


def interpret_probability(probability: float, threshold: float = config.DECISION_THRESHOLD) -> dict:
    """Convierte la probabilidad sigmoide en una decisión binaria.

    ``confidence`` es la probabilidad de la clase elegida (``p`` o ``1 - p``).
    Solo tiene sentido con un modelo entrenado y validado.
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


def main() -> None:
    """Punto de entrada provisional; la clasificación de imágenes es de la Fase 7."""
    raise NotImplementedError("La clasificación individual se implementará en la Fase 7.")


if __name__ == "__main__":
    main()
