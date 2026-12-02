"""Inferencia sobre imágenes nuevas.

Estado: PENDIENTE (punto 6 de la hoja de ruta; requiere un modelo entrenado).

Responsabilidades previstas:
- Cargar el modelo y sus metadatos desde ``config.MODELS_DIR``.
- Aplicar el mismo preprocesamiento usado en el entrenamiento.
- Devolver el resultado binario: 1 (TRUE, aprobada) o 0 (FALSE, no aprobada),
  junto con la confianza, comparándola con ``config.CONFIDENCE_THRESHOLD``.
"""


def main() -> None:
    """Punto de entrada provisional; la inferencia se implementará más adelante."""
    raise NotImplementedError("La inferencia se implementará en una fase posterior.")


if __name__ == "__main__":
    main()
