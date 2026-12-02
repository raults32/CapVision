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

Mapeo de clases (explícito en `software/config.py`, nunca derivado del orden alfabético de las carpetas):

| Carpeta | Clase | Resultado |
|---|---|---|
| `dataset/buenas/` | 1 | TRUE: taparrosca aprobada |
| `dataset/malas/` | 0 | FALSE: taparrosca no aprobada |

Guía completa de captura, importación, etiquetado, validación y división: [docs/dataset.md](docs/dataset.md).

## Arquitectura
Cámara -> OpenCV (captura y preprocesamiento) -> CNN (inferencia) -> decisión binaria -> interfaz y registro.
Usar iluminación estable y soporte fijo. Empezar con una tapa por inspección; evitar clasificar el fondo y contar repetidamente la misma tapa. Evaluar matriz de confusión, defectuosas aprobadas, buenas rechazadas y latencia. Comparar una CNN pequeña con aprendizaje por transferencia si es necesario.

## Estado actual
| Fase | Estado |
|---|---|
| Fase 1 – Planeación | Completada |
| Fase 2 – Entorno de desarrollo | Completada |
| Fase 3 – Cámara | Implementada y probada automáticamente; captura real verificada con la cámara integrada. **Pendiente:** validación manual de la vista previa en vivo, los controles de teclado y el montaje físico. |
| Fase 4 – Dataset | **Implementación técnica completada** (captura, importación, metadatos, validación, división y reportes, con pruebas automatizadas). **Pendiente:** validación manual de `collect_dataset` con cámara y **recolección del dataset real**, que hoy está vacío (0 imágenes). |
| Fase 5 – Construcción de la CNN | No iniciada |

Todavía no se ha entrenado ninguna red neuronal.

## Estructura de archivos
```
Seleccion-de-Taparoscas-con-computo-Bioinspirado/
├── captures/.gitkeep             # capturas de prueba de la cámara (no se suben a Git)
├── dataset/
│   ├── buenas/.gitkeep           # imágenes originales de tapas aprobadas (no se suben a Git)
│   ├── malas/.gitkeep            # imágenes originales de tapas defectuosas (no se suben a Git)
│   ├── metadata/.gitkeep         # images.csv: registro de cada imagen (no se sube a Git)
│   └── splits/.gitkeep           # train/validation/test.csv y split_config.json (no se suben a Git)
├── software/
│   ├── __init__.py
│   ├── config.py                 # rutas, clases, cámara, ROI, dataset y umbrales
│   ├── camera.py                 # CameraManager: captura con OpenCV (Fase 3)
│   ├── image_processing.py       # validación, ROI, recorte, redimensionado, BGR→RGB (Fase 3)
│   ├── dataset_manager.py        # DatasetManager: altas, importación, metadatos, correcciones (Fase 4)
│   ├── dataset_validator.py      # integridad, consistencia y calidad orientativa (Fase 4)
│   ├── dataset_split.py          # división 70/15/15 sin fuga de datos (Fase 4)
│   ├── train.py                  # base documentada – entrenamiento
│   ├── predict.py                # base documentada – inferencia
│   └── app.py                    # base documentada – interfaz Tkinter
├── models/.gitkeep               # modelos entrenados (no se suben a Git)
├── reports/dataset/.gitkeep      # reportes y gráficas generados (no se suben a Git)
├── scripts/
│   ├── __init__.py
│   ├── check_environment.py      # verificación del entorno
│   ├── test_camera.py            # prueba manual de cámara
│   ├── collect_dataset.py        # captura etiquetada con cámara (B/M/N/U/R/Q)
│   ├── import_dataset.py         # importación de fotografías existentes
│   ├── edit_dataset.py           # corrección de etiquetas y asignación de cap_id/lote
│   ├── validate_dataset.py       # validación del dataset
│   ├── split_dataset.py          # generación de los manifiestos de división
│   └── dataset_report.py         # estadísticas y gráficas
├── tests/
│   ├── conftest.py               # imágenes sintéticas en carpetas temporales
│   ├── test_environment.py
│   ├── test_camera.py
│   ├── test_image_processing.py
│   ├── test_dataset_manager.py
│   ├── test_dataset_validator.py
│   ├── test_dataset_split.py
│   ├── test_dataset_report.py
│   └── test_collect_dataset.py
├── docs/
│   ├── instalacion.md
│   ├── camara.md
│   └── dataset.md
├── .vscode/                      # intérprete .venv y extensiones recomendadas
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```
Cambios justificados respecto a las estructuras propuestas:
- `requirements.txt` está en la raíz (convención de `pip install -r` y de VS Code).
- `pytest.ini` permite importar `software` sin instalarlo y excluye por defecto las pruebas con cámara física.
- `scripts/__init__.py` permite ejecutar `python -m scripts.<herramienta>`.
- `software/dataset_split.py` separa la lógica de división del script para poder probarla.
- `scripts/edit_dataset.py` es la vía segura para corregir etiquetas y asignar `cap_id`/lote a imágenes importadas; sin ella, esas imágenes no podrían entrar en la división.
- `tests/conftest.py`, `tests/test_dataset_report.py` y `tests/test_collect_dataset.py` cubren el reporte y la lógica de teclado de la recolección.

## Dependencias
Python **3.12.7** (64 bits). Versiones exactas en [requirements.txt](requirements.txt). La Fase 4 no añadió dependencias.

| Librería | Versión | Uso |
|---|---|---|
| TensorFlow | 2.22.0 | Entrenamiento e inferencia de la CNN (CPU) |
| Keras | 3.15.1 | API de construcción del modelo |
| OpenCV (`opencv-python`) | 5.1.0.95 | Cámara, decodificación y calidad de imágenes |
| NumPy | 2.5.5 | Arreglos de imágenes |
| Pillow | 13.0.0 | Lectura/escritura de imágenes, integración con Tkinter |
| Scikit-learn | 1.9.1 | Métricas (Fase 5 en adelante) |
| Matplotlib | 3.11.2 | Gráficas del reporte del dataset |
| pytest | 9.2.0 | Pruebas automatizadas |
| Tkinter | Tk 8.6 | Interfaz futura (incluido con Python, no se instala con pip) |

Compatibilidad verificada: TensorFlow 2.22 requiere `numpy>=1.26` y `keras>=3.12`; OpenCV 5.1 requiere `numpy>=2`; NumPy 2.5.5 satisface ambos y `pip check` no reporta conflictos. TensorFlow ≥ 2.11 no usa GPU en Windows nativo; el proyecto funciona en CPU.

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

## Comandos disponibles
| Tarea | Comando |
|---|---|
| Verificar el entorno | `python scripts/check_environment.py` |
| Probar la cámara | `python -m scripts.test_camera --camera 0` |
| Capturar dataset con cámara | `python -m scripts.collect_dataset --lot lote_01` |
| Importar fotos (simulación) | `python -m scripts.import_dataset --source "C:\Fotos\Buenas" --label buenas --dry-run` |
| Importar fotos | `python -m scripts.import_dataset --source "C:\Fotos\Malas" --label malas [--recursive]` |
| Ver imágenes sin `cap_id` | `python -m scripts.edit_dataset list --pending` |
| Asignar tapa/lote | `python -m scripts.edit_dataset assign --file "buenas_2026*" --cap tapa_0050 --lot lote_02` |
| Corregir etiqueta | `python -m scripts.edit_dataset relabel --cap tapa_0007 --label malas --defect grieta` |
| Validar | `python -m scripts.validate_dataset` |
| Dividir 70/15/15 | `python -m scripts.split_dataset [--seed 42] [--group-by lot]` |
| Reporte y gráficas | `python -m scripts.dataset_report` |
| Pruebas automatizadas | `python -m pytest -v` |
| Prueba con cámara real | `python -m pytest -m hardware` |

Controles de `collect_dataset`: **B** buena · **M** mala · **1–8** tipo de defecto · **N** nueva tapa física · **R** ROI · **U** deshacer (con confirmación) · **Q/Esc** salir.

## Criterios de etiquetado (resumen)
- **buenas (1):** tapa completa, sin perforaciones, grietas, roturas ni deformaciones; superficie y color normales.
- **malas (0):** cualquier defecto visible que haría rechazar la tapa. Tipo de defecto auxiliar: perforación, grieta, deformación, rotura, defecto superficial, otro, no aplica o sin determinar.
- **No incluir:** fotos sin tapa, con varias tapas, fuera de la región de inspección o dudosas.
- Todas las fotos de una misma tapa física comparten `cap_id` y una sola etiqueta.
- Mismo fondo, iluminación y posición para ambas clases, y buenas y malas de cada color o modelo de tapa, para que la red no aprenda atajos.

## Resultados reales de las comprobaciones
Equipo de desarrollo: Windows 11 (AMD64), Python 3.12.7, 1 de diciembre de 2026.

`python scripts/check_environment.py` → **entorno correcto**: 21 `[OK]` (Python, sistema operativo, entorno virtual, 7 librerías, Tkinter, 9 carpetas y CPU) y 1 `[AVISO]`: sin GPU, que es lo esperado en Windows nativo.

`python -m pytest` → **162 pruebas aprobadas**, 0 fallidas (1 prueba de hardware excluida por defecto):

| Archivo | Pruebas | Cubre |
|---|---|---|
| `test_environment.py` | 29 | Dependencias, Tkinter, carpetas, rutas, mapeo de clases, operaciones básicas |
| `test_camera.py` | 26 | CameraManager con cámara simulada |
| `test_image_processing.py` | 30 | Validación, ROI, recorte, redimensionado, color |
| `test_dataset_manager.py` | 32 | Carpetas, guardado por clase, nombres únicos, metadatos, importación (duplicados, corruptas, vacías, simulación, subcarpetas), corrección de etiquetas con reversión, errores de escritura, estadísticas, dataset vacío |
| `test_dataset_validator.py` | 18 | Corruptas, vacías, formatos, inexistentes, sin metadatos, oscuras, claras, desenfocadas, resolución, duplicados exactos y casi duplicados, etiquetas inconsistentes, nombres |
| `test_dataset_split.py` | 18 | Reproducibilidad, independencia, sin fuga por `cap_id`/lote/duplicados, estratificación, pocas tapas, dataset vacío, pendientes, escritura y lectura |
| `test_dataset_report.py` | 2 | Dataset vacío sin estadísticas inventadas; gráficas |
| `test_collect_dataset.py` | 7 | Teclas B/M/N/R/U/Q/1-8, confirmación de deshacer, foto guardada sin superposiciones |

`python -m pytest -m hardware` → 1 aprobada (Fase 3, cámara integrada). Las pruebas del dataset usan imágenes sintéticas en carpetas temporales y nunca escriben en `dataset/`.

Herramientas ejecutadas sobre el dataset real (vacío):
- `validate_dataset`: 0 registros, sin incidencias.
- `split_dataset`: rechaza dividir porque el dataset está vacío (comportamiento esperado).
- `dataset_report`: `dataset_empty: true`, sin gráficas.
- `import_dataset --dry-run` con 3 imágenes sintéticas, 1 dañada y 1 de texto: 3 aceptadas, 1 omitida y 1 rechazada, sin copiar nada.

Mediciones de la cámara integrada (Fase 3, de noche con luz de interior): DSHOW 1280×720 a ≈10 FPS medidos (abre en 3,1 s); MSMF 1280×720 a ≈30 FPS (abre en 19,6 s).

## Estado de la recolección
**Dataset real: 0 imágenes** (0 buenas, 0 malas, 0 taparroscas físicas, 0 lotes). No hay división ni estadísticas reales. Meta orientativa: 200–500 imágenes por clase, de al menos 20 tapas físicas distintas por clase (mínimo técnico para dividir: 5 por clase). Esta cantidad no garantiza ninguna precisión.

## Registro de avances
### Fase 2 – Configuración del entorno
- Entorno virtual `.venv` con Python 3.12.7 y VS Code configurado (`.vscode/`).
- Dependencias con versiones exactas y compatibilidad verificada; Tkinter comprobado aparte.
- `software/config.py` con rutas `pathlib` relativas, mapeo `buenas=1`, `malas=0` y parámetros provisionales marcados.
- `scripts/check_environment.py`, pruebas básicas, `.gitignore` y `docs/instalacion.md`.
- Incidencia: la primera instalación falló por una caída de internet (`NameResolutionError` / `incomplete-download`); se resolvió con `pip install --resume-retries 10`.

### Fase 3 – Cámara y captura
- `CameraManager`: DirectShow con alternativas automáticas (Media Foundation, automático), cambio de índice, resolución y FPS reales, detección de desconexión, guardado verificado sin sobrescribir y liberación garantizada.
- `image_processing.py`: validación, ROI cuadrada centrada, recorte sin alterar el original, redimensionado y BGR→RGB.
- `scripts/test_camera.py` con superposición y controles C/R/Q. Guardado con `cv2.imencode` para admitir rutas con acentos.

### Fase 4 – Dataset
- `DatasetManager`: guardado por clase con nombres únicos, verificación en disco, registro en `images.csv` (16 columnas, rutas relativas, escritura atómica, reversión ante errores), importación con copia exacta, detección de duplicados SHA-256 y simulación, `cap_id` secuencial, bloqueo de tapas con dos etiquetas, corrección segura de etiquetas y estadísticas.
- `dataset_validator.py`: 9 tipos de error y 10 de advertencia, incluidos brillo, desenfoque (varianza del Laplaciano) y casi duplicados (dHash). No modifica imágenes.
- `dataset_split.py`: división 70/15/15 reproducible (semilla 42), agrupada por taparrosca o por lote, estratificada, con fusión de duplicados, exclusión explícita de pendientes, rechazo con pocas tapas y verificación final de fuga de datos. Registra la distribución real.
- Scripts `collect_dataset`, `import_dataset`, `edit_dataset`, `validate_dataset`, `split_dataset` y `dataset_report` (JSON + 4 gráficas con paleta apta para daltonismo).
- Fallo de diseño corregido durante las pruebas: al agrupar por lote, la primera versión rechazaba los lotes con tapas buenas y malas, que es lo normal en un lote. Ahora se reparten lotes completos y las contradicciones se detectan por taparrosca y por foto idéntica.

## Hoja de ruta
- [x] Fase 1. Planeación, alcance y arquitectura.
- [x] Fase 2. Configurar Python, entorno virtual y dependencias.
- [ ] Fase 3. Probar cámara y montaje de iluminación. *(implementación completa; falta validación manual)*
- [ ] Fase 4. Recolectar, etiquetar, validar y dividir el dataset. *(implementación completa; faltan validación manual y dataset real)*
- [ ] Fase 5. Construir y entrenar la CNN y guardar modelo y metadatos.
- [ ] Fase 6. Evaluar con imágenes independientes y ajustar el umbral en validación.
- [ ] Fase 7. Implementar inferencia sobre imágenes nuevas.
- [ ] Fase 8. Integrar captura en vivo y evitar inspecciones duplicadas.
- [ ] Fase 9. Crear interfaz de escritorio, indicadores y contadores.
- [ ] Fase 10. Validar el prototipo con tapas reales, medir errores y latencia.
- [ ] Fase 11. Documentar instalación, resultados y limitaciones.

## Limitaciones
- Los umbrales de brillo, enfoque y casi duplicados son orientativos; deben calibrarse con fotos reales del montaje.
- La validación detecta inconsistencias, pero no puede confirmar que una etiqueta sea correcta: eso requiere revisión humana.
- Las imágenes importadas no tienen ROI y su fecha es la de modificación del archivo.
- La búsqueda de casi duplicados es O(n²); para miles de imágenes puede tardar (opción `--no-similar`).
- La herramienta de recolección es una ventana de OpenCV, no la interfaz definitiva.

## Pendientes
**Validaciones manuales (requieren a una persona frente a la cámara):**
- Fase 3: `python -m scripts.test_camera` (vista previa en vivo, teclas C/R/Q, capturas sin superposiciones, webcam USB si existe).
- Fase 4: `python -m scripts.collect_dataset` (teclas B/M/N/U/R/1-8, mensajes verde y rojo, contadores, fotos en `dataset/buenas` y `dataset/malas` sin superposiciones).
- Montaje físico: soporte fijo, fondo uniforme, iluminación estable y ajuste de `ROI_SIZE_RATIO`.

**Dataset real:**
- Escribir los criterios de aceptación y defectos definitivos.
- Capturar o importar imágenes de muchas tapas físicas distintas por clase, con todos los tipos de defecto.
- Asignar `cap_id` y lote a las imágenes importadas; revisar advertencias con `validate_dataset`.
- Generar la división con `split_dataset` y el reporte con `dataset_report`.

**Fase 5 – Construcción de la CNN** (no iniciada; requiere autorización y un dataset real dividido):
- Cargar las imágenes desde `train.csv`, `validation.csv` y `test.csv`, aplicando el recorte de la ROI de forma consistente para capturas e importaciones.
- Definir el preprocesamiento definitivo (tamaño, normalización) y guardarlo junto al modelo con el mapeo de clases y el umbral.
- Aplicar *data augmentation* solo al conjunto de entrenamiento.
- Comparar una CNN pequeña con aprendizaje por transferencia; medir con validación y reservar prueba para la evaluación final.
