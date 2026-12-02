# Guía de instalación (Windows + Visual Studio Code)

Requisitos previos:

- Windows 10/11 de 64 bits.
- **Python 3.12** (64 bits) desde [python.org](https://www.python.org/downloads/windows/). Durante la instalación marca *Add python.exe to PATH* y deja activada la opción *tcl/tk and IDLE* (necesaria para Tkinter).
- Git para Windows.
- Visual Studio Code.

> Se usa Python 3.12 porque es la versión instalada en el equipo de desarrollo y está soportada por todas las dependencias fijadas en `requirements.txt`. No se recomienda la versión de Python de Microsoft Store.

## 1. Clonar el repositorio

```powershell
git clone https://github.com/Sojito312/Seleccion-de-Taparoscas-con-computo-Bioinspirado.git
cd Seleccion-de-Taparoscas-con-computo-Bioinspirado
```

## 2. Crear el entorno virtual

```powershell
py -3.12 -m venv .venv
```

Si el lanzador `py` no existe, usa `python -m venv .venv` (comprueba antes con `python --version` que sea 3.12).

## 3. Activar el entorno en Windows

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

CMD:

```bat
.venv\Scripts\activate.bat
```

Al activarse, la línea de comandos muestra `(.venv)` al inicio. Para salir: `deactivate`.

## 4. Instalar las dependencias

Con el entorno activo:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

La instalación descarga aproximadamente 500 MB (TensorFlow es la librería más grande). Tkinter **no** se instala con pip: viene incluido con Python.

## 5. Configurar Visual Studio Code

1. Abre la carpeta del proyecto: *File > Open Folder…*
2. Instala las extensiones recomendadas cuando VS Code lo sugiera (definidas en `.vscode/extensions.json`: Python, Pylance y Python Debugger).
3. El archivo `.vscode/settings.json` ya selecciona `.venv\Scripts\python.exe` como intérprete. Si no se aplica, pulsa `Ctrl+Shift+P` → *Python: Select Interpreter* → elige `.venv`.
4. Abre una terminal nueva (`` Ctrl+` ``); debe activarse `(.venv)` automáticamente.

## 6. Ejecutar las comprobaciones

```powershell
python scripts/check_environment.py
```

Cada línea muestra `[OK]`, `[ERROR]` o `[AVISO]`. La falta de GPU es solo un aviso: el proyecto funciona en CPU. El script termina con código 0 si todo es correcto.

## 7. Ejecutar las pruebas

```powershell
python -m pytest -v
```

En VS Code también puedes usar el panel *Testing* (icono de matraz). Las pruebas no necesitan imágenes, modelos ni cámara.

## 8. Solución de errores comunes

| Problema | Causa probable | Solución |
|---|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Política de ejecución de PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a activar, o usa CMD. |
| `No matching distribution found for tensorflow` | Python de 32 bits o versión no soportada | Instala Python 3.12 de 64 bits y recrea `.venv`. |
| `ImportError: DLL load failed` al importar TensorFlow | Falta Microsoft Visual C++ Redistributable | Instala *Microsoft Visual C++ Redistributable 2015-2022 (x64)* y reinicia la terminal. |
| `ModuleNotFoundError: No module named 'tkinter'` | Python instalado sin Tcl/Tk | Ejecuta el instalador de Python → *Modify* → marca *tcl/tk and IDLE*. |
| `ModuleNotFoundError: No module named 'software'` | Ejecución desde otra carpeta | Ejecuta los comandos desde la raíz del proyecto. |
| `[ERROR] Entorno virtual no activo` | Se usa el Python global | Activa `.venv` (paso 3) o selecciona el intérprete en VS Code (paso 5). |
| `[AVISO] GPU no detectada` | TensorFlow ≥ 2.11 no usa GPU de forma nativa en Windows | Es normal; el entrenamiento usará CPU. Para GPU se requeriría WSL2. |
| Instalación muy lenta o errores de archivos bloqueados | Carpeta sincronizada con OneDrive | Pausa la sincronización durante la instalación o clona el proyecto fuera de OneDrive. |
| Ruta demasiado larga al instalar | Límite de 260 caracteres de Windows | Activa *Long Paths* en Windows o clona el repositorio en una ruta más corta. |
