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
Usar iluminación estable y soporte fijo. Empezar con una tapa por inspección; evitar clasificar el fondo y contar repetidamente la misma tapa. Evaluar matriz de confusión, defectuosas aprobadas, buenas rechazadas y latencia.

## Red neuronal convolucional (Fase 5)
CNN propia, sin modelos preentrenados, construida con la API funcional de Keras en [`software/model.py`](software/model.py). Explicación académica completa (neurona, convolución, ReLU, pooling, sigmoide, BCE, Adam, retropropagación, sobreajuste y relación con la visión biológica): [docs/red_neuronal.md](docs/red_neuronal.md).

| Capa | Salida | Parámetros |
|---|---|---|
| Entrada RGB | 128×128×3 | 0 |
| Rescaling 1/255 (única normalización) | 128×128×3 | 0 |
| Conv2D 32 3×3 ReLU + MaxPool 2×2 | 64×64×32 | 896 |
| Conv2D 64 3×3 ReLU + MaxPool 2×2 | 32×32×64 | 18 496 |
| Conv2D 128 3×3 ReLU + MaxPool 2×2 | 16×16×128 | 73 856 |
| GlobalAveragePooling2D | 128 | 0 |
| Dense 64 ReLU | 64 | 8 256 |
| Dropout 0.3 | 64 | 0 |
| Dense 1 Sigmoid → P(buena) | 1 | 65 |
| **Total (todos entrenables)** | | **101 569** |

**Clasificación binaria:** la salida es la probabilidad de que la tapa sea **buena (1)**; `p ≥ DECISION_THRESHOLD` (0.5, provisional) → aprobada. Compilación: Adam (lr 0.001), entropía cruzada binaria y métricas `accuracy`, `precision`, `recall`, `auc`, `tp`, `tn`, `fp`, `fn`. **FP = tapa mala aprobada (error crítico)**; FN = tapa buena rechazada.

**Pipeline de datos** ([`software/data_pipeline.py`](software/data_pipeline.py)): lee los manifiestos `train/validation/test.csv` de la Fase 4 sin crear divisiones nuevas; valida columnas, etiquetas, `class_id`, duplicados, rutas, ROI y archivos; verifica que no haya fuga entre conjuntos; carga con OpenCV, recorta la ROI si existe, hace la imagen cuadrada **sin deformarla** (`pad` con bandas negras por defecto, o `crop`), redimensiona a 128×128 y convierte a RGB. Mezcla solo `train`; lotes + `prefetch`. El mismo preprocesamiento (`image_processing.prepare_for_model`) servirá para la inferencia.

**Aumento de datos** ([`software/augmentation.py`](software/augmentation.py)), solo en entrenamiento: rotación ±14°, traslación ±5 %, zoom ±10 %, brillo ±10 %, contraste ±10 %. Sin espejos (invertirían textos impresos), sin ruido, desenfoque ni borrado de regiones (podrían ocultar o fabricar defectos). Desactivado en validación, prueba e inferencia.

**Parámetros configurables** (`software/config.py`): `IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_CHANNELS`, `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS`, `DROPOUT_RATE`, `RANDOM_SEED`, `DECISION_THRESHOLD`, `CONV_FILTERS`, `DENSE_UNITS`, `ASPECT_STRATEGY`, `AUG_*`, rutas `MODEL_PATH`, `REPORTS_PATH`, `TRAIN/VALIDATION/TEST_SPLIT_PATH` y parámetros de callbacks.

**Estado del modelo:** construido ✅ · compilado ✅ · probado técnicamente ✅ · **entrenado ❌ · evaluado ❌**. No existe ningún archivo de pesos; `models/metadata.json` describe la arquitectura, el mapeo, el preprocesamiento y el umbral provisional, con `"trained": false`.

## Entrenamiento y evaluación (Fase 6)
Guías académicas: [docs/entrenamiento.md](docs/entrenamiento.md) (épocas, lotes, learning rate, descenso de gradiente, retropropagación, BCE, Adam, curvas, sobreajuste, subajuste, EarlyStopping) y [docs/evaluacion.md](docs/evaluacion.md) (matriz de confusión, métricas, ROC, Precision-Recall, umbral, calibración, generalización).

| Estado de la Fase 6 | |
|---|---|
| 1. Sistema de entrenamiento implementado | ✅ |
| 2. Sistema de entrenamiento probado técnicamente | ✅ con datos sintéticos en carpetas temporales |
| 3. Dataset real validado | ❌ el dataset real tiene 0 imágenes |
| 4. Modelo entrenado | ❌ pendiente |
| 5. Modelo evaluado | ❌ pendiente |
| 6. Modelo preparado para inferencia | ❌ pendiente |

**La Fase 6 no está completa:** las herramientas funcionan, pero el entrenamiento y la evaluación reales se harán cuando exista el dataset. No hay métricas, curvas, matrices de confusión, umbral elegido ni modelo entrenado reales.

**Configuración del entrenamiento** (`software/config.py`, sobrescribible por terminal): entrada 128×128×3, lote 32, máximo 30 épocas, Adam con lr 0.001, dropout 0.3, semilla 42, entropía cruzada binaria, aumento de datos solo en `train`, pesos de clase calculados con `train`, umbral inicial 0.5. Callbacks: EarlyStopping (`val_loss`, paciencia 7, restaura los mejores pesos), ModelCheckpoint (mejor `val_loss`), ReduceLROnPlateau (`val_loss`, factor 0.5, paciencia 3, mínimo 1e-6), CSVLogger, TensorBoard y corte ante NaN.

**Flujo:**
1. `python -m software.train` valida el dataset (metadatos, imágenes corruptas, duplicados, etiquetas, resoluciones, balance, división y fuga). Si está vacío o tiene errores críticos, **no entrena**. Si todo está bien, entrena con `train`, monitorea con `validation` y registra todo en `experiments/run_<fecha>_<hora>/` (configuración, versiones, hashes de los manifiestos, historial, mejor modelo, 6 curvas y diagnóstico de sobreajuste/subajuste). Ctrl+C conserva los checkpoints y marca la corrida como `interrumpido`.
2. `python -m software.evaluate --split validation` calcula todas las métricas (accuracy, precision, recall, F1, AUC-ROC, Average Precision, specificity, balanced accuracy, FPR, FNR, VP/VN/FP/FN, tasa de defectuosas aprobadas FP/(FP+VN), tasa de detección VN/(VN+FP), tasa de buenas rechazadas FN/(FN+VP), Brier y calibración). Genera la matriz de confusión (conteos y normalizada), las curvas ROC y Precision-Recall (buenas y malas como positiva), el análisis de errores y la galería.
3. `python -m scripts.optimize_threshold` elige el umbral **solo con validación**. Por defecto toma el que rechaza menos buenas con ≤ 5 % de defectuosas aprobadas, y lo congela.
4. `python -m software.evaluate --split test` hace la evaluación final con el umbral congelado. Queda registrada y no puede repetirse sin `--force-retest`. Después ya no se puede cambiar el umbral.
5. `python -m software.evaluate --split test --promote` copia el modelo a `models/modelo_taparroscas.keras` con `metadata.json`, `class_mapping.json` y `evaluation_summary.json`. Conserva la versión anterior y lo marca como `experimental` salvo que cumpla los criterios provisionales (≥ 20 tapas por clase en test, FPR ≤ 5 %, recall ≥ 80 %). Nunca se presenta como apto para uso industrial.

**Experimentos realizados con datos reales:** ninguno.

## Estado actual
| Fase | Estado |
|---|---|
| Fase 1 – Planeación | Completada |
| Fase 2 – Entorno de desarrollo | Completada |
| Fase 3 – Cámara | Implementada y probada automáticamente; captura real verificada con la cámara integrada. **Pendiente:** validación manual de la vista previa en vivo, los controles de teclado y el montaje físico. |
| Fase 4 – Dataset | **Implementación técnica completada** (captura, importación, metadatos, validación, división y reportes, con pruebas automatizadas). **Pendiente:** validación manual de `collect_dataset` con cámara y **recolección del dataset real**, que hoy está vacío (0 imágenes). |
| Fase 5 – Construcción de la CNN | **Completada**: arquitectura, compilación, pipeline `tf.data`, aumento de datos, base de entrenamiento, metadatos y pruebas técnicas. |
| Fase 6 – Entrenamiento y evaluación | **Sistema implementado y probado técnicamente.** **Pendiente:** entrenamiento y evaluación reales (dataset real vacío). |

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
│   ├── model.py                  # arquitectura, compilación, verificación y metadatos de la CNN (Fase 5)
│   ├── data_pipeline.py          # manifiestos -> tf.data, sin fuga ni doble normalización (Fase 5)
│   ├── augmentation.py           # aumento de datos solo para entrenamiento (Fase 5)
│   ├── train.py                  # entrenamiento real, callbacks, monitoreo y prueba técnica (Fase 6)
│   ├── experiment_manager.py     # carpetas y registro de experimentos (Fase 6)
│   ├── training_visualizer.py    # curvas de aprendizaje, gráficas de evaluación, diagnóstico (Fase 6)
│   ├── evaluate.py               # métricas, matrices, ROC/PR, test protegido, promoción (Fase 6)
│   ├── threshold_optimizer.py    # barrido y selección del umbral con validación (Fase 6)
│   ├── error_analysis.py         # CSV de errores, casos dudosos, galería (Fase 6)
│   ├── predict.py                # interpretación de la salida; inferencia en Fase 7
│   └── app.py                    # base documentada – interfaz Tkinter
├── experiments/.gitkeep          # una carpeta por entrenamiento (no se sube a Git)
├── models/
│   ├── .gitkeep                  # modelos y versiones anteriores (no se suben a Git)
│   └── metadata.json             # metadatos del modelo (sí se versiona; sin pesos)
│                                 # tras promover: modelo_taparroscas.keras, class_mapping.json, evaluation_summary.json
├── reports/
│   ├── dataset/.gitkeep          # reportes y gráficas del dataset (no se suben a Git)
│   └── model/                    # model_summary.txt y model_architecture.json (se versionan)
├── scripts/
│   ├── __init__.py
│   ├── check_environment.py      # verificación del entorno
│   ├── test_camera.py            # prueba manual de cámara
│   ├── collect_dataset.py        # captura etiquetada con cámara (B/M/N/U/R/Q)
│   ├── import_dataset.py         # importación de fotografías existentes
│   ├── edit_dataset.py           # corrección de etiquetas y asignación de cap_id/lote
│   ├── validate_dataset.py       # validación del dataset
│   ├── split_dataset.py          # generación de los manifiestos de división
│   ├── dataset_report.py         # estadísticas y gráficas
│   ├── inspect_model.py          # resumen de la arquitectura de la CNN
│   ├── optimize_threshold.py     # umbral con validación (Fase 6)
│   └── generate_training_report.py  # reporte y comparación de experimentos (Fase 6)
├── tests/
│   ├── conftest.py               # imágenes sintéticas en carpetas temporales
│   ├── test_environment.py
│   ├── test_camera.py
│   ├── test_image_processing.py
│   ├── test_dataset_manager.py
│   ├── test_dataset_validator.py
│   ├── test_dataset_split.py
│   ├── test_dataset_report.py
│   ├── test_collect_dataset.py
│   ├── test_model.py
│   ├── test_data_pipeline.py
│   ├── test_augmentation.py
│   ├── test_training.py
│   ├── test_experiment_manager.py
│   └── test_evaluation.py
├── docs/
│   ├── instalacion.md
│   ├── camara.md
│   ├── dataset.md
│   ├── red_neuronal.md           # explicación académica de la CNN
│   ├── entrenamiento.md          # explicación académica del entrenamiento
│   └── evaluacion.md             # métricas, umbral y evaluación independiente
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
- `models/metadata.json` y `reports/model/` se versionan porque son texto pequeño que documenta el modelo; los pesos (`*.keras`) y los registros de entrenamiento no.
- Los experimentos van en `experiments/` en la raíz, como propone la Fase 6. El modelo promovido se llama `models/modelo_taparroscas.keras`; el nombre `taparroscas_cnn.keras` de la Fase 5 nunca llegó a usarse.
- `scripts/optimize_threshold.py` y `scripts/generate_training_report.py` reutilizan la lógica de `software/`, que es la que prueban los tests.
- Los manifiestos de división incluyen ahora la columna `roi` para que el pipeline recorte la misma región usada al capturar (los manifiestos antiguos sin ella siguen siendo válidos).

## Dependencias
Python **3.12.7** (64 bits). Versiones exactas en [requirements.txt](requirements.txt). La Fase 6 añadió **TensorBoard 2.21.0**: TensorFlow 2.22 ya no lo instala, y el callback `TensorBoard` no funciona sin él. `pip check` no reporta conflictos. `pydot` y Graphviz siguen siendo **opcionales** (diagrama de la red).

| Librería | Versión | Uso |
|---|---|---|
| TensorFlow | 2.22.0 | Entrenamiento e inferencia de la CNN (CPU) |
| Keras | 3.15.1 | API de construcción del modelo |
| TensorBoard | 2.21.0 | Registros y visualización del entrenamiento |
| OpenCV (`opencv-python`) | 5.1.0.95 | Cámara, decodificación y calidad de imágenes |
| NumPy | 2.5.5 | Arreglos de imágenes |
| Pillow | 13.0.0 | Lectura/escritura de imágenes, integración con Tkinter |
| Scikit-learn | 1.9.1 | Métricas de evaluación (Fase 6) |
| Matplotlib | 3.11.2 | Gráficas del dataset, curvas de aprendizaje y evaluación |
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
| Inspeccionar la CNN | `python -m scripts.inspect_model` |
| Prueba técnica de entrenamiento | `python -m software.train --smoke-test` |
| Entrenar | `python -m software.train [--epochs 50 --batch-size 32 --learning-rate 0.001 --dropout 0.3 --name base]` |
| Evaluar en validación | `python -m software.evaluate --split validation [--run run_<id>]` |
| Optimizar el umbral | `python -m scripts.optimize_threshold [--criterion max_fpr --max-fpr 0.05 --step 0.01]` |
| Evaluación final | `python -m software.evaluate --split test [--promote]` |
| Reporte / comparación | `python -m scripts.generate_training_report [--compare]` |
| TensorBoard | `tensorboard --logdir experiments` |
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
Equipo de desarrollo: Windows 11 (AMD64), Python 3.12.7, 1–2 de diciembre de 2026.

`python scripts/check_environment.py` → **entorno correcto**: 23 `[OK]` (Python, sistema operativo, entorno virtual, 8 librerías, Tkinter, 10 carpetas y CPU) y 1 `[AVISO]`: sin GPU, que es lo esperado en Windows nativo.

`python -m pytest` → **281 pruebas aprobadas**, 0 fallidas (1 prueba de hardware excluida por defecto):

| Archivo | Pruebas | Cubre |
|---|---|---|
| `test_environment.py` | 30 | Dependencias, Tkinter, carpetas, rutas, mapeo de clases, operaciones básicas |
| `test_camera.py` | 26 | CameraManager con cámara simulada |
| `test_image_processing.py` | 30 | Validación, ROI, recorte, redimensionado, color |
| `test_dataset_manager.py` | 32 | Carpetas, guardado por clase, nombres únicos, metadatos, importación (duplicados, corruptas, vacías, simulación, subcarpetas), corrección de etiquetas con reversión, errores de escritura, estadísticas, dataset vacío |
| `test_dataset_validator.py` | 18 | Corruptas, vacías, formatos, inexistentes, sin metadatos, oscuras, claras, desenfocadas, resolución, duplicados exactos y casi duplicados, etiquetas inconsistentes, nombres |
| `test_dataset_split.py` | 18 | Reproducibilidad, independencia, sin fuga por `cap_id`/lote/duplicados, estratificación, pocas tapas, dataset vacío, pendientes, escritura y lectura |
| `test_dataset_report.py` | 2 | Dataset vacío sin estadísticas inventadas; gráficas |
| `test_collect_dataset.py` | 7 | Teclas B/M/N/R/U/Q/1-8, confirmación de deshacer, foto guardada sin superposiciones |
| `test_model.py` | 27 | Dimensiones, 101 569 parámetros, capas y activaciones, compilación, métricas con buenas=positiva, forward sigmoide finita, backward sin NaN, guardar/cargar, nombre final protegido, metadatos, interpretación del umbral |
| `test_data_pipeline.py` | 32 | Manifiestos inválidos o vacíos, mapeo explícito, fuga entre conjuntos, RGB, `pad`/`crop` sin deformar, ROI, imágenes corruptas, lotes, normalización una sola vez, orden fijo en validación, igualdad con la ruta de inferencia, pesos de clase |
| `test_augmentation.py` | 10 | Sin espejos por defecto, desactivado en inferencia, rango y forma, transformaciones suaves, etiquetas intactas, límites |
| `test_training.py` | 21 | Hiperparámetros y argumentos, callbacks (configuración y solo `val_loss`), corte ante NaN, mejor época, semillas, verificación previa (dataset válido, sin metadatos, manifiestos vacíos, clase ausente, imagen inválida, fuga), entrenamiento corto real con registro completo, test nunca cargado ni modificado, interrupción y fallo no marcados como completados, prueba técnica |
| `test_experiment_manager.py` | 8 | Estructura, no sobrescritura, estados, último/completado, comparación, hashes, versiones |
| `test_evaluation.py` | 20 | Métricas con valores conocidos, métricas no calculables, FP en la matriz, curvas de defectos invertidas, calibración, criterios de umbral, umbral nunca con test, análisis de errores, CSV, galería, criterios de promoción, cadena completa (validación → umbral → test protegido → promoción con versión anterior → reporte), manifiesto modificado |

`python -m pytest -m hardware` → 1 aprobada (Fase 3, cámara integrada). Las pruebas del dataset usan imágenes sintéticas en carpetas temporales y nunca escriben en `dataset/`.

Herramientas ejecutadas sobre el dataset real (vacío):
- `validate_dataset`: 0 registros, sin incidencias.
- `split_dataset`: rechaza dividir porque el dataset está vacío (comportamiento esperado).
- `dataset_report`: `dataset_empty: true`, sin gráficas.
- `import_dataset --dry-run` con 3 imágenes sintéticas, 1 dañada y 1 de texto: 3 aceptadas, 1 omitida y 1 rechazada, sin copiar nada.

Fase 5 (CPU, sin GPU):
- `python -m scripts.inspect_model` → 101 569 parámetros (101 569 entrenables, 0 no entrenables), igual al cálculo teórico; forward de prueba con salida 2×1 finita en [0, 1]; diagrama omitido porque pydot/Graphviz no están instalados.
- `python -m software.train --smoke-test` → datos **sintéticos** (el dataset real está vacío); 10/10 tensores de pesos cambiaron tras 2 pasos; pérdida finita; callbacks y guardado/carga de un modelo temporal correctos; `models/metadata.json` escrito con estado *construido, compilado, probado técnicamente*. **Estos números no son métricas del modelo.**

Fase 6, con el dataset real **vacío**:
- `python -m software.train` → `NO SE ENTRENÓ` / `ENTRENAMIENTO REAL PENDIENTE`: no existen los metadatos del dataset (salida 1). No se crea ningún experimento.
- `python -m software.evaluate --split validation`, `--split test` y `python -m scripts.optimize_threshold` → `ERROR: No hay experimentos completados` (salida 1).
- `python -m scripts.generate_training_report --compare` → `No hay experimentos registrados todavía`.
- Prueba técnica de toda la cadena con un dataset **sintético** temporal (14 tapas por clase, fuera del proyecto): entrenamiento completado, evaluación en validación, umbral congelado, test bloqueado antes de congelar, umbral bloqueado después de test y promoción como `experimental` por tener pocas tapas en test. **Esos números no son métricas del clasificador** y no se reportan como tales.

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

### Fase 5 – Construcción de la CNN
- `model.py`: CNN funcional 128×128×3 → 3 bloques Conv/MaxPool → GAP → Dense 64 → Dropout 0.3 → sigmoide (101 569 parámetros), compilada con Adam y BCE, verificación técnica de la salida, metadatos y guardado `.keras` protegido.
- `data_pipeline.py`: manifiestos de la Fase 4 → `tf.data`, con validación exhaustiva, detección de fuga, recorte de ROI, cuadrado sin deformar y normalización solo dentro del modelo.
- `augmentation.py`: aumento suave y configurable, solo para entrenamiento.
- `train.py` (prueba técnica y base de la Fase 6), `predict.interpret_probability`, `scripts/inspect_model.py` y `docs/red_neuronal.md`.
- Resolución de entrada cambiada de 224 (provisional) a 128×128; se añadió la columna `roi` a los manifiestos de división.

### Fase 6 – Entrenamiento y evaluación (sistema)
- `train.py`: entrenamiento real con validación previa del dataset, CLI configurable, callbacks (EarlyStopping 7, ModelCheckpoint, ReduceLROnPlateau 3, CSVLogger, TensorBoard, TerminateOnNaN), monitoreo por época con lr y duración, y manejo de Ctrl+C y NaN.
- `experiment_manager.py`, `training_visualizer.py`, `evaluate.py`, `threshold_optimizer.py`, `error_analysis.py`, `scripts/optimize_threshold.py` y `scripts/generate_training_report.py`.
- Protecciones del conjunto de prueba: nunca se carga al entrenar; se verifica su hash; exige umbral congelado; queda registrada cada evaluación; y el umbral se bloquea después de evaluar test.
- Fallo corregido gracias a las pruebas: un Ctrl+C antes de la primera época provocaba un error porque Keras aún no había creado el historial.
- Dependencia añadida: TensorBoard 2.21.0.

## Hoja de ruta
- [x] Fase 1. Planeación.
- [x] Fase 2. Entorno de desarrollo.
- [ ] Fase 3. Cámara. *(implementación completa; falta validación manual)*
- [ ] Fase 4. Dataset. *(implementación completa; faltan validación manual y dataset real)*
- [x] Fase 5. Construcción de la CNN.
- [ ] Fase 6. Entrenamiento y evaluación.
- [ ] Fase 7. Clasificación individual.
- [ ] Fase 8. Clasificación en tiempo real.
- [ ] Fase 9. Interfaz gráfica.
- [ ] Fase 10. Pruebas finales.

## Limitaciones
- Los umbrales de brillo, enfoque y casi duplicados son orientativos; deben calibrarse con fotos reales del montaje.
- La validación detecta inconsistencias, pero no puede confirmar que una etiqueta sea correcta: eso requiere revisión humana.
- Las imágenes importadas no tienen ROI y su fecha es la de modificación del archivo.
- La búsqueda de casi duplicados es O(n²); para miles de imágenes puede tardar (opción `--no-similar`).
- La herramienta de recolección es una ventana de OpenCV, no la interfaz definitiva.
- La CNN no está entrenada: no hay ninguna métrica de desempeño. Las salidas actuales son ≈0.5 para cualquier imagen.
- Los umbrales del diagnóstico de sobreajuste/subajuste y los criterios de promoción (≥ 20 tapas por clase, FPR ≤ 5 %, recall ≥ 80 %) son decisiones provisionales del proyecto, no garantías.
- Con pocas tapas en test, las métricas finales tendrán mucha incertidumbre (con 10 malas, un error cambia la FPR en 10 puntos).
- El score sigmoide no se asume calibrado; debe comprobarse con la tabla de calibración.
- Con pocas imágenes, una CNN entrenada desde cero puede sobreajustar; la arquitectura es pequeña a propósito, pero solo los datos reales dirán si basta.
- La estrategia `pad` añade bandas negras; si buenas y malas se capturan con resoluciones u orientaciones distintas, la red podría usar esas bandas como atajo. La ROI cuadrada de las capturas con cámara evita el problema.
- El entrenamiento usa solo CPU (TensorFlow no usa GPU en Windows nativo).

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

**Fase 6 – Ejecución real** (cuando exista el dataset dividido):
- `python -m software.train --name base` y revisar curvas y `diagnosis.json`.
- `python -m software.evaluate --split validation`, revisar errores y, si hace falta, nuevos experimentos independientes (`--compare`).
- `python -m scripts.optimize_threshold` y **solo entonces** `python -m software.evaluate --split test --promote`.
- Documentar en este README las métricas reales de validación y prueba, el umbral elegido y las limitaciones observadas.

**Fase 7 – Clasificación individual** (no iniciada; requiere autorización y un modelo promovido):
- Cargar `models/modelo_taparroscas.keras` y su `metadata.json` (umbral, preprocesamiento).
- Clasificar una imagen con `image_processing.prepare_for_model` y `predict.interpret_probability`, sin aumento de datos.
- Mostrar resultado, score y advertencia si el modelo es `experimental`.
