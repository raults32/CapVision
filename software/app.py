"""Punto de entrada de la interfaz de TapaVision AI.

Desde la Fase 9 la interfaz definitiva es la **aplicación web móvil** (``frontend/``)
servida por el backend local FastAPI (``backend/``). Este módulo se conserva solo
como acceso directo: ``python -m software.app`` equivale a ``python -m backend.main``.
"""

import sys


def main(argv: list[str] | None = None) -> int:
    from backend.main import main as run_backend

    return run_backend(argv)


if __name__ == "__main__":
    sys.exit(main())
