"""Verificación del entorno de desarrollo.

Uso (desde la raíz del proyecto, con el entorno virtual activo):

    python scripts/check_environment.py

Muestra el resultado de cada comprobación como [OK], [ERROR] o [AVISO] y
termina con código 0 si no hay errores, o 1 si alguna comprobación obligatoria
falla. La ausencia de GPU se reporta como aviso, no como error.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

# Reduce los mensajes informativos de TensorFlow en la consola.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Permite importar "software" al ejecutar el script desde cualquier carpeta.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402

# Versión de Python soportada por las dependencias fijadas en requirements.txt.
MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 13)

# Nombre mostrado -> nombre del módulo que se importa.
PACKAGES: dict[str, str] = {
    "TensorFlow": "tensorflow",
    "Keras": "keras",
    "TensorBoard": "tensorboard",
    "OpenCV": "cv2",
    "NumPy": "numpy",
    "Matplotlib": "matplotlib",
    "Scikit-learn": "sklearn",
    "Pillow": "PIL",
}

errores = 0


def reportar(estado: str, nombre: str, detalle: str) -> None:
    """Imprime una línea de resultado y contabiliza los errores."""
    global errores
    if estado == "ERROR":
        errores += 1
    print(f"[{estado:<5}] {nombre:<22} {detalle}")


def comprobar_python() -> None:
    """Verifica que la versión de Python esté dentro del rango compatible."""
    version = sys.version_info[:3]
    texto = ".".join(map(str, version))
    if MIN_PYTHON <= version[:2] <= MAX_PYTHON:
        reportar("OK", "Python", texto)
    else:
        rango = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}-{MAX_PYTHON[0]}.{MAX_PYTHON[1]}"
        reportar("ERROR", "Python", f"{texto} (se requiere {rango})")


def comprobar_sistema() -> None:
    """Muestra el sistema operativo; el proyecto se desarrolla en Windows."""
    descripcion = f"{platform.system()} {platform.release()} ({platform.machine()})"
    estado = "OK" if platform.system() == "Windows" else "AVISO"
    reportar(estado, "Sistema operativo", descripcion)


def comprobar_entorno_virtual() -> None:
    """Comprueba que Python se ejecute dentro de un entorno virtual."""
    if sys.prefix != sys.base_prefix:
        reportar("OK", "Entorno virtual", sys.prefix)
    else:
        reportar("ERROR", "Entorno virtual", "no activo (ejecuta .venv\\Scripts\\activate)")


def comprobar_paquetes() -> dict[str, object]:
    """Importa cada dependencia y muestra su versión. Devuelve los módulos cargados."""
    modulos: dict[str, object] = {}
    for nombre, modulo in PACKAGES.items():
        try:
            mod = importlib.import_module(modulo)
            modulos[modulo] = mod
            reportar("OK", nombre, getattr(mod, "__version__", "versión desconocida"))
        except Exception as exc:  # cualquier fallo de importación es un error
            reportar("ERROR", nombre, f"{type(exc).__name__}: {exc}")
    return modulos


def comprobar_tkinter() -> None:
    """Tkinter viene con el instalador de Python; no se instala con pip."""
    try:
        import tkinter

        reportar("OK", "Tkinter", f"Tk {tkinter.TkVersion}")
    except Exception as exc:
        reportar("ERROR", "Tkinter", f"{exc} (reinstala Python con 'tcl/tk and IDLE')")


def comprobar_carpetas() -> None:
    """Verifica que existan las carpetas definidas en config.py."""
    for carpeta in config.REQUIRED_DIRECTORIES:
        relativa = carpeta.relative_to(config.PROJECT_ROOT).as_posix()
        if carpeta.is_dir():
            reportar("OK", "Carpeta", relativa)
        else:
            reportar("ERROR", "Carpeta", f"{relativa} no existe")


def comprobar_dispositivos(modulos: dict[str, object]) -> None:
    """Lista CPU y GPU reconocidas por TensorFlow. La GPU es opcional."""
    tf = modulos.get("tensorflow")
    if tf is None:
        reportar("ERROR", "Dispositivos TF", "TensorFlow no disponible")
        return
    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    if cpus:
        reportar("OK", "CPU (TensorFlow)", f"{len(cpus)} dispositivo(s)")
    else:
        reportar("ERROR", "CPU (TensorFlow)", "no se detectó CPU")
    if gpus:
        reportar("OK", "GPU (TensorFlow)", f"{len(gpus)} dispositivo(s)")
    else:
        reportar("AVISO", "GPU (TensorFlow)", "no detectada; se usará CPU (no es obligatoria)")


def main() -> int:
    """Ejecuta todas las comprobaciones y devuelve el código de salida."""
    print("=" * 64)
    print(" Verificación del entorno - Clasificador de taparroscas")
    print("=" * 64)
    comprobar_python()
    comprobar_sistema()
    comprobar_entorno_virtual()
    modulos = comprobar_paquetes()
    comprobar_tkinter()
    comprobar_carpetas()
    comprobar_dispositivos(modulos)
    print("-" * 64)
    if errores:
        print(f"Resultado: {errores} comprobación(es) con ERROR.")
        return 1
    print("Resultado: entorno correcto.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
