# Selección de taparroscas con cómputo bioinspirado

## Problema y objetivo
Automatizar la inspección visual de taparroscas buenas y defectuosas mediante una cámara conectada a una computadora y una red neuronal convolucional (CNN). Reducir la selección manual y medir la calidad de la clasificación.

## Alcance definitivo
- No utilizar ESP32, Arduino, LDR, sensores infrarrojos (FC-51) ni comunicación serial.
- Cámara conectada directamente a la PC.
- Software local en Python con OpenCV, TensorFlow/Keras y una interfaz de escritorio (Tkinter propuesta). Sin APIs externas de inteligencia artificial: todo el procesamiento es local.
- Clasificación binaria: TRUE/1 = buena; FALSE/0 = mala o no aprobada. Registrar por separado baja confianza, ausencia de tapa y errores de captura; no contarlos como defectos confirmados.
- El prototipo realiza inspección y clasificación digital; la separación física requiere un mecanismo adicional fuera del alcance inicial.

## Dataset
dataset/buenas/ y dataset/malas/ contienen fotografías etiquetadas. Definir criterios de aceptación y defectos visibles. Capturar distintas tapas físicas, lotes, orientaciones e iluminación representativa. Separar entrenamiento, validación y prueba por tapa física o lote para evitar fuga de datos (70/15/15 como propuesta). No publicar imágenes industriales sin autorización.
Guardar explícitamente el mapa de clases buenas=1, malas=0, el preprocesamiento y el umbral de decisión junto al modelo.

## Arquitectura
Cámara -> OpenCV (captura y preprocesamiento) -> CNN (inferencia) -> decisión binaria -> interfaz y registro.
Usar iluminación estable y soporte fijo. Empezar con una tapa por inspección; evitar clasificar el fondo y contar repetidamente la misma tapa. Evaluar matriz de confusión, defectuosas aprobadas, buenas rechazadas y latencia. Comparar una CNN pequeña con aprendizaje por transferencia si es necesario.

## Estado actual
- **Fase 1 – Planeación:** completada.
- **Fase 2 – Entorno de desarrollo:** completada.
- **Fase 3 – Cámara y captura:** implementada y probada automáticamente; captura real verificada con la cámara integrada del equipo de desarrollo. **Pendiente:** validación manual de la vista previa en vivo, de los controles de teclado y del montaje físico.
- Todavía no se ha entrenado ninguna red neuronal.

## Estructura de archivos
```
Seleccion-de-Taparoscas-con-computo-Bioinspirado/
├── captures/.gitkeep             # capturas de prueba de la cámara (no se suben a Git)
├── dataset/
│   ├── buenas/.gitkeep           # imágenes de tapas aprobadas (no se suben a Git)
│   └── malas/.gitkeep            # imágenes de tapas defectuosas (no se suben a Git)
├── software/
│   ├── __init__.py
│   ├── config.py                 # rutas, clases, cámara, ROI y parámetros provisionales
│   ├── camera.py                 # CameraManager: captura con OpenCV (Fase 3)
│   ├── image_processing.py       # validación, ROI, recorte, redimensionado, BGR→RGB (Fase 3)
│   ├── train.py                  # base documentada – entrenamiento
│   ├── predict.py                # base documentada – inferencia
│   └── app.py                    # base documentada – interfaz Tkinter
├── models/.gitkeep               # modelos entrenados (no se suben a Git)
├── scripts/
│   ├── __init__.py
│   ├── check_environment.py      # verificación del entorno
│   └── test_camera.py            # prueba manual de cámara con vista previa
├── tests/
│   ├── test_environment.py
│   ├── test_camera.py            # con simulador de cámara + 1 prueba de hardware opcional
│   └── test_image_processing.py
├── docs/
│   ├── instalacion.md
│   └── camara.md
├── .vscode/                      # intérprete .venv y extensiones recomendadas
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```
Cambios justificados respecto a la estructura prevista originalmente:
- `requirements.txt` se ubica en la raíz (no en `software/`) porque es la convención de `pip install -r` y de VS Code.
- `pytest.ini` permite que las pruebas importen el paquete `software` sin instalarlo y excluye por defecto las pruebas que requieren cámara física.
- `scripts/__init__.py` permite ejecutar `python -m scripts.test_camera`.

Las imágenes, capturas y modelos se mantienen fuera de Git mediante `.gitignore`; solo se versionan los `.gitkeep`.

## Dependencias
Python **3.12.7** (64 bits). Versiones exactas en [requirements.txt](requirements.txt):

| Librería | Versión | Uso |
|---|---|---|
| TensorFlow | 2.22.0 | Entrenamiento e inferencia de la CNN (CPU) |
| Keras | 3.15.1 | API de construcción del modelo |
| OpenCV (`opencv-python`) | 5.1.0.95 | Cámara y procesamiento de imágenes |
| NumPy | 2.5.5 | Arreglos de imágenes |
| Pillow | 13.0.0 | Lectura/escritura de imágenes, integración con Tkinter |
| Scikit-learn | 1.9.1 | Métricas y división del dataset |
| Matplotlib | 3.11.2 | Gráficas de entrenamiento y evaluación |
| pytest | 9.2.0 | Pruebas automatizadas |
| Tkinter | Tk 8.6 | Interfaz futura (incluido con Python, no se instala con pip) |

Compatibilidad verificada: Python 3.12 está soportado por todas las versiones; TensorFlow 2.22 requiere `numpy>=1.26` y `keras>=3.12`, y OpenCV 5.1 requiere `numpy>=2`, por lo que NumPy 2.5.5 satisface ambos. `pip check` no reporta conflictos. TensorFlow ≥ 2.11 no usa GPU en Windows nativo; el proyecto funciona en CPU.

## Instalación rápida
Guía completa y solución de errores: [docs/instalacion.md](docs/instalacion.md).

```powershell
git clone https://github.com/Sojito312/Seleccion-de-Taparoscas-con-computo-Bioinspirado.git
cd Seleccion-de-Taparoscas-con-computo-Bioinspirado
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python scripts/check_environment.py
python -m pytest -v
python -m scripts.test_camera         # prueba de cámara (ver docs/camara.md)
```

## Resultados reales de las comprobaciones
Equipo de desarrollo: Windows 11 (AMD64), Python 3.12.7, 1 de diciembre de 2026.

`python scripts/check_environment.py` → **entorno correcto** (código de salida 0): 18 comprobaciones `[OK]` (Python, sistema operativo, entorno virtual, 7 librerías, Tkinter, 6 carpetas y CPU) y 1 `[AVISO]`: GPU no detectada, lo cual es esperado en Windows nativo y no es obligatorio.

`python -m pytest -v` → **82 pruebas aprobadas**, 0 fallidas (1 prueba de hardware excluida por defecto):
- `test_environment.py`: 26 (importaciones, Tkinter, carpetas, rutas, mapeo de clases, operación básica de TensorFlow, CNN mínima de Keras, OpenCV, Pillow, scikit-learn, Matplotlib).
- `test_camera.py`: 26 (con simulador de cámara: apertura, backends alternativos, cámara ocupada o inexistente, desconexión, liberación de recursos, nombres únicos, guardado sin superposiciones, rutas con acentos, errores al guardar).
- `test_image_processing.py`: 30 (validación, ROI, recorte, redimensionado, BGR→RGB, preparación provisional).

`python -m pytest -m hardware` → **1 aprobada** con la cámara integrada del equipo de desarrollo: abre la cámara, lee fotogramas, guarda la captura original y el recorte de la ROI, y libera el dispositivo.

Medición real con la cámara integrada (`Integrated Camera`, índice 0, de noche con luz de interior):

| Backend | Resolución obtenida | FPS del controlador | FPS medidos | Tiempo de apertura |
|---|---|---|---|---|
| DSHOW | 1280×720 (solicitada) | 30 | ≈10 | 3,1 s |
| MSMF | 1280×720 (solicitada) | 30 | ≈30 | 19,6 s |

Con DirectShow se obtuvieron ≈10 FPS incluso a 640×480 y con cualquier códec, lo que indica que la exposición automática limita los FPS con poca luz. Se mantiene `DSHOW` como backend predeterminado porque abre mucho más rápido; si se necesitan 30 FPS se puede usar `--backend MSMF` o mejorar la iluminación. Estos valores corresponden a una cámara concreta; otras cámaras darán resultados diferentes.

## Registro de avances
### Fase 2 – Configuración del entorno
- Entorno virtual `.venv` con Python 3.12.7 y VS Code configurado para usarlo (`.vscode/`).
- Dependencias con versiones exactas y compatibilidad verificada; Tkinter comprobado aparte.
- `software/config.py`: rutas con `pathlib` relativas al repositorio, mapeo de clases `buenas=1`, `malas=0` y parámetros provisionales marcados.
- Módulos base documentados (`train.py`, `predict.py`, `app.py`) sin funcionalidad simulada.
- `scripts/check_environment.py`, pruebas básicas, `.gitignore` y `docs/instalacion.md`.
- Incidencia: la primera instalación falló por una caída de la conexión a internet (`NameResolutionError` / `incomplete-download`). Se resolvió reintentando con `pip install --resume-retries 10`, que reutilizó los paquetes ya descargados.

### Fase 3 – Cámara y captura
- `CameraManager` (`software/camera.py`): apertura con DirectShow y alternativas automáticas (Media Foundation, automático), selección y cambio de índice, resolución y FPS solicitados frente a reales, lectura con detección de desconexión, guardado verificado sin sobrescribir y liberación garantizada (`with`).
- `software/image_processing.py`: validación, ROI cuadrada centrada adaptable a cualquier resolución, recorte sin alterar el original, redimensionado, BGR→RGB y una preparación provisional sin normalizar.
- `scripts/test_camera.py`: vista previa con superposición informativa, ROI activable y capturas (`C`, `R`, `Q`/`Esc`), selección de cámara (`--camera`), backend (`--backend`) y búsqueda de cámaras (`--list`).
- Capturas en `captures/` con nombres `captura_AAAAMMDD_HHMMSS.jpg` y `..._roi.jpg`, excluidas de Git.
- Guardado mediante `cv2.imencode` en lugar de `cv2.imwrite`, para que funcione en rutas de Windows con acentos o ñ.
- Documentación en [docs/camara.md](docs/camara.md): funcionamiento, configuración, controles, ROI, errores frecuentes, iluminación y posición de la cámara.

## Hoja de ruta
- [x] Fase 1. Planeación, alcance y arquitectura.
- [x] Fase 2. Configurar Python, entorno virtual y dependencias.
- [ ] Fase 3. Probar cámara y montaje de iluminación. *(implementación completa; falta validación manual)*
- [ ] Fase 4. Preparar dataset y criterios de etiquetado.
- [ ] Fase 5. Entrenar CNN y guardar modelo y metadatos.
- [ ] Fase 6. Evaluar con imágenes independientes y ajustar umbral en validación.
- [ ] Fase 7. Implementar inferencia sobre imágenes nuevas.
- [ ] Fase 8. Integrar captura en vivo y evitar inspecciones duplicadas.
- [ ] Fase 9. Crear interfaz de escritorio, indicadores y contadores.
- [ ] Fase 10. Validar prototipo con tapas reales, medir errores y latencia.
- [ ] Fase 11. Documentar instalación, resultados y limitaciones.

## Pendientes
**Validación manual de la Fase 3** (requiere a una persona frente a la cámara):
- Ejecutar `python -m scripts.test_camera` y confirmar que el video se ve en tiempo real con la superposición.
- Probar `R` (activar/desactivar la ROI), `C` (capturar con y sin ROI) y `Q`/`Esc`/cerrar ventana.
- Revisar en `captures/` que las imágenes no tengan textos ni recuadros y que el recorte `_roi` coincida con el recuadro.
- Si hay una webcam USB, probar `--list` y `--camera 1`.
- Montar el soporte fijo, el fondo uniforme y la iluminación (ver docs/camara.md, sección 9) y ajustar `ROI_SIZE_RATIO`.

**Fase 4 – Dataset** (no iniciada; requiere autorización): definir criterios de aceptación y defectos, capturar y etiquetar tapas en `dataset/buenas` y `dataset/malas`, y planificar la división por tapa física o lote.
