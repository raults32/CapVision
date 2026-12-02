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
- Todavía no se ha implementado la cámara ni entrenado ninguna red neuronal.

## Estructura de archivos
```
Seleccion-de-Taparoscas-con-computo-Bioinspirado/
├── dataset/
│   ├── buenas/.gitkeep        # imágenes de tapas aprobadas (no se suben a Git)
│   └── malas/.gitkeep         # imágenes de tapas defectuosas (no se suben a Git)
├── software/
│   ├── __init__.py
│   ├── config.py              # rutas, mapeo de clases y parámetros provisionales
│   ├── camera.py              # base documentada – Fase 3
│   ├── train.py               # base documentada – entrenamiento
│   ├── predict.py             # base documentada – inferencia
│   └── app.py                 # base documentada – interfaz Tkinter
├── models/.gitkeep            # modelos entrenados (no se suben a Git)
├── tests/test_environment.py  # pruebas básicas del entorno
├── scripts/check_environment.py
├── docs/instalacion.md        # guía de instalación paso a paso
├── .vscode/                   # intérprete .venv y extensiones recomendadas
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```
Cambios justificados respecto a la estructura prevista originalmente:
- `requirements.txt` se ubica en la raíz (no en `software/`) porque es la convención de `pip install -r` y de VS Code.
- Se añadió `pytest.ini` para que las pruebas importen el paquete `software` sin instalarlo.

Las imágenes y los modelos se mantienen fuera de Git mediante `.gitignore`; solo se versionan los `.gitkeep` que conservan las carpetas.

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
```

## Resultados reales de las comprobaciones
Equipo de desarrollo: Windows 11 (AMD64), Python 3.12.7, 1 de diciembre de 2026.

`python scripts/check_environment.py` → **entorno correcto** (código de salida 0): 17 comprobaciones `[OK]` (Python, sistema operativo, entorno virtual, 7 librerías, Tkinter, 5 carpetas y CPU) y 1 `[AVISO]`: GPU no detectada, lo cual es esperado en Windows nativo y no es obligatorio.

`python -m pytest -v` → **25 pruebas aprobadas**, 0 fallidas: importación de las 7 dependencias, Tkinter, existencia de carpetas, resolución de rutas, mapeo de clases, operación básica de TensorFlow, CNN mínima de Keras (sin entrenar), OpenCV, Pillow, scikit-learn y Matplotlib.

## Registro de avances
### Fase 2 – Configuración del entorno
- Entorno virtual `.venv` con Python 3.12.7 y VS Code configurado para usarlo (`.vscode/`).
- Dependencias con versiones exactas y compatibilidad verificada; Tkinter comprobado aparte.
- `software/config.py`: rutas con `pathlib` relativas al repositorio, mapeo de clases `buenas=1`, `malas=0` y parámetros provisionales marcados.
- Módulos base documentados (`camera.py`, `train.py`, `predict.py`, `app.py`) sin funcionalidad simulada.
- `scripts/check_environment.py`, pruebas básicas, `.gitignore` y `docs/instalacion.md`.
- Incidencia: la primera instalación falló por una caída de la conexión a internet (`NameResolutionError` / `incomplete-download`). Se resolvió reintentando con `pip install --resume-retries 10`, que reutilizó los paquetes ya descargados.

## Hoja de ruta
- [x] Fase 1. Planeación, alcance y arquitectura.
- [x] Fase 2. Configurar Python, entorno virtual y dependencias.
- [ ] Fase 3. Probar cámara y montaje de iluminación.
- [ ] Fase 4. Preparar dataset y criterios de etiquetado.
- [ ] Fase 5. Entrenar CNN y guardar modelo y metadatos.
- [ ] Fase 6. Evaluar con imágenes independientes y ajustar umbral en validación.
- [ ] Fase 7. Implementar inferencia sobre imágenes nuevas.
- [ ] Fase 8. Integrar captura en vivo y evitar inspecciones duplicadas.
- [ ] Fase 9. Crear interfaz de escritorio, indicadores y contadores.
- [ ] Fase 10. Validar prototipo con tapas reales, medir errores y latencia.
- [ ] Fase 11. Documentar instalación, resultados y limitaciones.

## Pendiente para la Fase 3 (cámara con OpenCV)
- Implementar `software/camera.py`: abrir la cámara con `cv2.VideoCapture(config.CAMERA_INDEX)` (probar backend `cv2.CAP_DSHOW` en Windows), leer fotogramas y liberar el dispositivo.
- Detectar y reportar errores de captura (cámara ausente, fotograma vacío) sin contarlos como tapas defectuosas.
- Mostrar una vista previa y guardar capturas de prueba fuera de Git.
- Medir resolución real y FPS de la cámara para confirmar o ajustar `IMAGE_SIZE`.
- Definir el montaje físico: soporte fijo, fondo uniforme e iluminación estable.
- Añadir pruebas de la cámara que se omitan automáticamente si no hay cámara conectada.
