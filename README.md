# Selección de taparroscas con cómputo bioinspirado

**TapaVision AI**: inspección de taparroscas con una red neuronal convolucional que se ejecuta en una computadora local y se usa desde la cámara de un iPhone.

## Problema y objetivo
Automatizar la inspección visual de taparroscas buenas y defectuosas mediante una cámara y una red neuronal convolucional (CNN) ejecutada en una computadora. Reducir la selección manual y medir la calidad de la clasificación.

> *Quiero abrir una página web desde mi celular, activar la cámara trasera, colocar una taparrosca frente a ella y recibir el resultado de la inteligencia artificial ejecutada en mi computadora.*

## Alcance definitivo
- No utilizar ESP32, Arduino, LDR, sensores infrarrojos (FC-51) ni comunicación serial.
- **Interfaz definitiva (Fase 9): aplicación web móvil de una sola pantalla** (React + TypeScript + Vite) abierta en Safari del iPhone, con la cámara trasera. Sin app nativa (ni Swift/SwiftUI), sin aplicación de escritorio como interfaz definitiva.
- **Backend local en Python** (FastAPI) en la PC Windows: OpenCV y el modelo **TensorFlow/Keras** existente. Sin TensorFlow.js, sin servicios de IA externos, sin bases de datos externas ni servidores contratados: todo ocurre en la red Wi-Fi local por HTTPS.
- Las herramientas de la PC (cámara USB/integrada, captura del dataset, entrenamiento, `live_inspection`) se conservan para desarrollo y diagnóstico.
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
```
iPhone · Safari (React)                              PC Windows · FastAPI (misma Wi-Fi)
cámara trasera → Canvas → JPEG ──HTTPS /api/predict──▶ OpenCV (validar, ROI)
                                                       → detector de presencia + máquina de estados
                                                       → CNN Keras (TaparroscaClassifier)
resultado grande TRUE / FALSE ◀────── JSON ──────────── → decisión estabilizada (3 predicciones)
```
Detalle en [docs/arquitectura_web.md](docs/arquitectura_web.md). En la PC sigue disponible la cadena de las fases 3–8: Cámara → OpenCV → CNN → decisión binaria → registro.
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

## Clasificación individual (Fase 7)
Guía académica: [docs/inferencia.md](docs/inferencia.md). Cubre la diferencia con el entrenamiento, la propagación hacia adelante, la sigmoide, el umbral, la incertidumbre, la clasificación frente a la detección, el rendimiento y la integración con la cámara.

| Estado de la Fase 7 | |
|---|---|
| 1. Motor de inferencia implementado | ✅ |
| 2. Motor de inferencia probado técnicamente | ✅ con un modelo **sintético** (score según el brillo) en carpetas temporales |
| 3. Modelo entrenado disponible | ❌ `models/modelo_taparroscas.keras` no existe (depende de la Fase 6) |
| 4. Clasificación real comprobada | ❌ pendiente |

**La Fase 7 no está completa:** el motor funciona, pero no puede clasificar taparroscas reales hasta que exista un modelo entrenado y promovido. Con el proyecto actual, todos los comandos responden `MODELO_NO_DISPONIBLE` y `CLASIFICACIÓN REAL PENDIENTE`.

**Arquitectura de la inferencia:**

```text
foto ─► validación ─► decodificación (igual que el dataset) ─► prepare_for_model (ROI, pad/crop, tamaño del modelo, BGR→RGB)
     ─► lote (1, alto, ancho, 3) float32 0-255 ─► CNN (Rescaling…sigmoide) ─► score ─► score ≥ umbral ─► PredictionResult
```

- `software/model_loader.py` (`ModelLoader`): exige el modelo `.keras` y su `metadata.json` con `trained: true`. Verifica la entrada, la salida sigmoide (None, 1), la capa Rescaling, el mapeo `buenas=1/malas=0` y que el umbral coincida en `metadata.json`, `class_mapping.json` y `evaluation_summary.json`. Carga con `compile=False` y una caché, para no volver a cargar el mismo modelo.
- `software/predict.py` (`TaparroscaClassifier`): tiene `predict_image(ruta)`, `predict_array(matriz)`, `prepare_input`, `predict_score`, `interpret` e `info`. No carga TensorFlow al importarse y nunca modifica los pesos ni las imágenes.
- `software/prediction_result.py` (`PredictionResult`): incluye identificador, fecha, imagen, versión del modelo, clase, `score_good`, `score_bad`, umbral, `approved`, estado, tiempos de preprocesamiento, inferencia y total, resolución, advertencias y error. Lo que no puede obtenerse queda en `null`.
- `software/prediction_logger.py`: historial en `reports/predictions/predictions.csv` y `.jsonl`, sin duplicados ni fotografías. Cada registro está marcado como `prediccion_operativa` (no es evaluación).
- `software/result_overlay.py`: dibuja sobre una copia de la imagen. Verde = aprobada, rojo = no aprobada, amarillo = requiere revisión, gris = error. Solo marca el borde de la imagen completa, porque la CNN no localiza defectos.

**Modelo, entrada, umbral y mapeo:** se leen del modelo promovido y de sus metadatos, nunca de suposiciones. La resolución sale de `model.input_shape` (hoy la arquitectura usa 128×128×3), la estrategia de aspecto de `metadata.json` (`pad`) y el umbral de `decision_threshold`, elegido con validación en la Fase 6. Como todavía no hay modelo promovido, **no existe un umbral seleccionado**: el `metadata.json` actual es el de la Fase 5 (umbral provisional 0.5, `trained: false`), y el cargador lo rechaza. Regla: `approved = score ≥ umbral` → 1 = buena = **TRUE**; si no, 0 = mala = **FALSE**.

**Estados de inspección:** `APROBADA`, `NO_APROBADA`, `REQUIERE_REVISION` (zona alrededor del umbral, desactivada salvo que la validación la justifique) e `IMAGEN_INVALIDA`, `MODELO_NO_DISPONIBLE` y `ERROR_DE_INFERENCIA`. Los tres últimos no se aprueban, pero tampoco cuentan como defectos confirmados. La CNN binaria no garantiza que la imagen contenga una tapa; la detección de presencia corresponde a la Fase 8.

**Ejemplos de clasificación real:** ninguno todavía (no hay modelo entrenado).

**Benchmark real** (`python -m scripts.benchmark_inference --untrained-architecture --repetitions 100`; Intel Core i5-10210U, CPU; arquitectura de la Fase 5 **sin entrenar**, que tiene el mismo costo de cómputo que la entrenada; imagen de 1280×720):

| ms | media | mediana | p95 | mín | máx |
|---|---|---|---|---|---|
| Preprocesamiento | 5.06 | 4.63 | 7.65 | 3.34 | 12.10 |
| Inferencia | 6.32 | 5.83 | 8.13 | 4.34 | 20.62 |
| Total por imagen | 11.37 | 10.37 | 17.07 | 7.87 | 24.97 |

La carga del modelo tardó 107 ms y la primera inferencia 98.6 ms. Eso equivale a ≈ 88 imágenes/s de capacidad de **cómputo**, no al ritmo de una línea de producción, porque faltan la cámara, el transporte y los actuadores. Hay que repetir la medición con el modelo entrenado.

## Clasificación en tiempo real (Fase 8)
Guía técnica: [docs/tiempo_real.md](docs/tiempo_real.md). Protocolo de prueba con tapas reales: [docs/protocolo_inspeccion.md](docs/protocolo_inspeccion.md).

| Estado de la Fase 8 | |
|---|---|
| 1. Inspección en tiempo real implementada | ✅ |
| 2. Probada con simulación | ✅ escenas sintéticas, video sintético y un modelo **sintético** (76 pruebas nuevas) |
| 3. Modelo entrenado disponible | ❌ `models/modelo_taparroscas.keras` no existe |
| 4. Validación física con la cámara | ⚠️ parcial: cámara integrada abierta, fondo calibrado, 15 s sin falsas detecciones con la escena quieta. **Pendiente:** el protocolo con tapas físicas |
| 5. Clasificación de taparroscas reales | ❌ pendiente (no hay modelo) |

**La Fase 8 no está completa:** el sistema funciona por simulación, pero falta validarlo con tapas físicas y no puede clasificar tapas reales sin un modelo entrenado.

**Arquitectura** (secuencial, un solo hilo; el modelo se carga una vez):

```text
cámara/video ─► ROI (la de la recolección) ─► PresenceDetector (sustracción de fondo)
            ─► InspectionManager (máquina de estados + histéresis)
                 └─ solo en CLASSIFYING: TaparroscaClassifier.predict_array ─► PredictionStabilizer (ventana 5, mediana)
            ─► InspectionResult (una por tapa) ─► SessionManager (CSV/JSONL) + PerformanceMonitor
```

- `software/presence_detector.py`: fondo calibrado con la mediana de 15 fotogramas de la ROI vacía (se rechaza si la escena se movió); en cada fotograma compensa el brillo con el anillo exterior de la ROI, calcula la diferencia, umbraliza, aplica morfología y analiza los contornos. Estados: `ROI_VACIA`, `POSIBLE_TAPA`, `TAPA_PRESENTE`, `MULTIPLES_OBJETOS`, `PRESENCIA_AMBIGUA` y `SIN_CALIBRAR`. No exige forma circular, porque una tapa deformada también debe inspeccionarse.
- `software/inspection_manager.py`: `WAITING_FOR_CAP → CAP_DETECTED → STABILIZING → CLASSIFYING → APPROVED/REJECTED/REVIEW_REQUIRED → WAITING_FOR_REMOVAL`, además de `INCOMPLETE`, `ERROR` y `PAUSED`. La presencia exige 5 fotogramas **y** 150 ms; la estabilidad, 300 ms con un desplazamiento ≤ 5 %; la ausencia, 5 fotogramas **y** 300 ms. El tiempo máximo por tapa es de 4 s.
- `software/prediction_stabilizer.py`: ventana de 5 scores con la estrategia `median` (también `mean`, `vote` y `consecutive`). Si la dispersión es > 0.30 o menos del 80 % de los scores coinciden, el resultado es `REVIEW_REQUIRED`. Usa el **mismo umbral** del modelo promovido.
- `software/inspection_result.py`: `APPROVED`, `REJECTED`, `REVIEW_REQUIRED`, `INCOMPLETE` y `ERROR`. Solo APPROVED y REJECTED son decisiones válidas. **La ausencia de tapa no genera inspección y nunca se cuenta como defecto.**
- `software/session_manager.py`: `sessions/session_AAAAMMDD_HHMMSS/` contiene `session_config.json`, `inspections.csv`, `inspections.jsonl`, `summary.json` y `evidence/` (solo con la tecla C). Registra cada inspección una sola vez. Los porcentajes se calculan sobre decisiones válidas y no son exactitud.
- `software/performance_monitor.py`: FPS de captura y visualización, inferencias/s, inspecciones/min (≠ FPS) y la media, mediana y p95 de cada etapa.
- `software/realtime_classifier.py` (`RealtimeInspector`, `CameraSource`, `VideoSource`) y `scripts/live_inspection.py` (ventana OpenCV **provisional**, no es la interfaz definitiva).

**Duplicados:** cada ciclo de presencia recibe su propio `INS-000001`… y, tras la decisión, el sistema exige ver la ROI vacía de forma estable antes de aceptar otra tapa. Una tapa que permanece minutos frente a la cámara genera una sola inspección, y un parpadeo de 2 fotogramas no cuenta como retirada.

**Controles:** Espacio pausa/reanuda · F calibra el fondo · R muestra la ROI · C guarda evidencia · S exporta el resumen · Q/Esc sale.

## Aplicación web móvil (Fase 9)

### Preprocesamiento CLAHE y umbral de defecto

Las nuevas corridas de `python -m software.train --gradcam` guardan un modelo que usa el recorte central, escala de grises y CLAHE. El mapa Grad-CAM se guarda en `plots/gradcam.png` dentro del experimento. La proporción inicial de la ROI es 0.50 del lado menor del fotograma. Con el montaje original se busca que la taparrosca ocupe aproximadamente el 65 % del ancho del recorte. Ajusta `TAPAVISION_CAP_ROI_SIZE_RATIO`, `TAPAVISION_CAP_ROI_OFFSET_X` y `TAPAVISION_CAP_ROI_OFFSET_Y` antes de entrenar. Los desplazamientos se expresan como fracciones del ancho y alto del fotograma. FastAPI recupera los valores del modelo entrenado.

`POST /api/predict` conserva los campos de la interfaz y añade `clase`, `probabilidad_defecto` y `umbral_usado`. Con un modelo CLAHE, la configuración `TAPAVISION_DEFECT_THRESHOLD` tiene un valor inicial de 0.70. Una probabilidad de defecto igual o superior produce `Mala`. Los modelos anteriores se cargan con el preprocesamiento y el umbral de sus metadatos. Evalúa el nuevo modelo con tapas buenas y malas fotografiadas bajo los mismos fondos y montajes antes de activarlo para la inspección.

El iPhone abre `https://<IP-de-la-PC>:8000`, activa la cámara trasera y envía ~2 fotogramas por segundo (una sola petición a la vez) al backend local, que ejecuta la CNN y devuelve **TRUE** (buena, clase 1) o **FALSE** (mala, clase 0). Una sola pantalla: nombre, indicador de conexión, cámara con recuadro de inspección, resultado grande (✓ TAPARROSCA BUENA verde · ✕ TAPARROSCA MALA rojo · ESPERANDO TAPARROSCA · ANALIZANDO · REQUIERE REVISIÓN · errores específicos), score, iniciar/detener cámara, calibrar fondo y contadores. Si no hay cámara se puede tomar o elegir una foto.

```powershell
cd frontend; npm install; npm run build; cd ..            # una vez (requiere Node.js 22+)
.\.venv\Scripts\python.exe -m scripts.generate_certs       # certificados HTTPS locales
.\iniciar_web.bat                                          # verifica todo e inicia el backend
```

Guías: [conexión del iPhone y HTTPS](docs/conexion_iphone.md) · [backend y endpoints](docs/backend.md) · [pruebas](docs/pruebas_web.md).

Sin modelo entrenado la app funciona en **modo de solo presencia** y muestra "SIN MODELO ENTRENADO": nunca inventa resultados ni muestra "mala" por un error.

## Estado actual
| Fase | Estado |
|---|---|
| Fase 1 – Planeación | Completada |
| Fase 2 – Entorno de desarrollo | Completada |
| Fase 3 – Cámara | Implementada y probada automáticamente; captura real verificada con la cámara integrada. **Pendiente:** validación manual de la vista previa en vivo, los controles de teclado y el montaje físico. |
| Fase 4 – Dataset | **Implementación técnica completada** (captura, importación, metadatos, validación, división y reportes, con pruebas automatizadas). **Pendiente:** validación manual de `collect_dataset` con cámara y **recolección del dataset real**, que hoy está vacío (0 imágenes). |
| Fase 5 – Construcción de la CNN | **Completada**: arquitectura, compilación, pipeline `tf.data`, aumento de datos, base de entrenamiento, metadatos y pruebas técnicas. |
| Fase 6 – Entrenamiento y evaluación | **Sistema implementado y probado técnicamente.** **Pendiente:** entrenamiento y evaluación reales (dataset real vacío). |
| Fase 7 – Clasificación individual | **Motor de inferencia implementado y probado técnicamente** (modelo sintético). **Pendiente:** clasificación real (no hay modelo entrenado). |
| Fase 8 – Clasificación en tiempo real | **Implementada y probada con simulación**; cámara real verificada en modo de solo presencia. **Pendiente:** protocolo con tapas físicas y clasificación real (no hay modelo). |
| Fase 9 – Aplicación web móvil con backend local | **Implementada y probada técnicamente** (backend, frontend, HTTPS local; pruebas automatizadas con datos simulados y ejecución local en la PC). **Pendiente:** validación en un iPhone real y con taparroscas físicas; clasificación real (no hay modelo). |
| Fase 10 – Pruebas finales, optimización y documentación | No iniciada (requiere autorización). |

Todavía no se ha entrenado ninguna red neuronal, así que no existe ninguna clasificación real de taparroscas.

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
│   ├── __init__.py               # desactiva oneDNN antes de importar TensorFlow (Fase 7)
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
│   ├── model_loader.py           # carga y verificación del modelo entrenado (Fase 7)
│   ├── predict.py                # TaparroscaClassifier: motor de inferencia (Fase 7)
│   ├── prediction_result.py      # resultado estructurado y estados de inspección (Fase 7)
│   ├── prediction_logger.py      # historial de predicciones operativas (Fase 7)
│   ├── result_overlay.py         # superposición del resultado sobre una copia (Fase 7)
│   ├── presence_detector.py      # presencia por sustracción de fondo (Fase 8)
│   ├── prediction_stabilizer.py  # ventana de scores y decisión estable (Fase 8)
│   ├── inspection_result.py      # resultado de una inspección completa (Fase 8)
│   ├── inspection_manager.py     # máquina de estados, una inspección por tapa (Fase 8)
│   ├── session_manager.py        # carpetas de sesión, CSV/JSONL y resumen (Fase 8)
│   ├── performance_monitor.py    # FPS, latencias e inspecciones por minuto (Fase 8)
│   ├── realtime_classifier.py    # RealtimeInspector: cámara/video + presencia + CNN (Fase 8)
│   └── app.py                    # acceso directo: inicia el backend web (Fase 9)
├── backend/                      # API local FastAPI (Fase 9)
│   ├── main.py                   # aplicación, seguridad, arranque HTTPS y URL para el iPhone
│   ├── config.py                 # límites, sesiones y parámetros de inspección web (provisionales)
│   ├── schemas.py                # respuestas JSON (estados, TRUE/FALSE, contadores)
│   ├── network.py                # IP privadas de la PC y verificación del certificado
│   ├── routes/health.py          # GET /api/health y /api/model-info
│   ├── routes/prediction.py      # sesiones, calibración y POST /api/predict
│   └── services/classifier_service.py  # modelo único, validación de imágenes y sesiones
├── frontend/                     # app web móvil React + TypeScript + Vite (Fase 9)
│   ├── index.html, package.json, vite.config.ts, tsconfig.json
│   └── src/
│       ├── App.tsx, main.tsx, styles.css     # pantalla única y estilos centralizados
│       ├── components/           # CameraView, InspectionResult, ConnectionStatus
│       ├── hooks/useCamera.ts    # cámara trasera, captura en Canvas, errores de permiso
│       ├── services/             # api.ts, inspectionLoop.ts, resultView.ts
│       ├── types/prediction.ts
│       └── test/ y *.test.ts(x)  # pruebas Vitest con backend simulado
├── certs/                        # CA y certificado HTTPS locales (se generan; NUNCA se suben)
├── iniciar_web.bat               # verifica el entorno e inicia el backend (no instala nada)
├── experiments/.gitkeep          # una carpeta por entrenamiento (no se sube a Git)
├── sessions/                     # sesiones de inspección y calibración del fondo (se crea al usarse; no se sube)
├── models/
│   ├── .gitkeep                  # modelos y versiones anteriores (no se suben a Git)
│   └── metadata.json             # metadatos del modelo (sí se versiona; sin pesos)
│                                 # tras promover: modelo_taparroscas.keras, class_mapping.json, evaluation_summary.json
├── reports/
│   ├── dataset/.gitkeep          # reportes y gráficas del dataset (no se suben a Git)
│   ├── predictions/              # historial y lotes de predicciones (se crea al usarse; no se sube)
│   ├── benchmark/                # mediciones de rendimiento (se crea al usarse; no se sube)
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
│   ├── generate_training_report.py  # reporte y comparación de experimentos (Fase 6)
│   ├── classify_image.py         # clasificación de una foto (--image/--select/--show/--json) (Fase 7)
│   ├── classify_folder.py        # clasificación de una carpeta con exportación CSV/JSON (Fase 7)
│   ├── benchmark_inference.py    # medición del tiempo de inferencia (Fase 7)
│   ├── live_inspection.py        # inspección en tiempo real con cámara o video (Fase 8)
│   └── generate_certs.py         # CA local y certificado HTTPS; --serve-ca para el iPhone (Fase 9)
├── tests/
│   ├── conftest.py               # imágenes, escenas y modelos sintéticos en carpetas temporales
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
│   ├── test_evaluation.py
│   ├── test_model_loader.py
│   ├── test_predict.py
│   ├── test_prediction_result.py
│   ├── test_prediction_logger.py
│   ├── test_batch_classification.py
│   ├── test_presence_detector.py
│   ├── test_prediction_stabilizer.py
│   ├── test_inspection_manager.py
│   ├── test_realtime_classifier.py
│   ├── test_session_manager.py
│   └── test_performance_monitor.py
├── docs/
│   ├── instalacion.md
│   ├── camara.md
│   ├── dataset.md
│   ├── red_neuronal.md           # explicación académica de la CNN
│   ├── entrenamiento.md          # explicación académica del entrenamiento
│   ├── evaluacion.md             # métricas, umbral y evaluación independiente
│   ├── inferencia.md             # cómo decide la red sobre una imagen nueva (Fase 7)
│   ├── tiempo_real.md            # presencia, máquina de estados y estabilización (Fase 8)
│   ├── protocolo_inspeccion.md   # prueba manual con taparroscas reales (Fase 8)
│   ├── arquitectura_web.md       # arquitectura de la app web y del backend (Fase 9)
│   ├── backend.md                # endpoints, seguridad y configuración (Fase 9)
│   ├── conexion_iphone.md        # HTTPS, CA local, firewall y conexión del iPhone (Fase 9)
│   └── pruebas_web.md            # pruebas automatizadas y procedimiento manual (Fase 9)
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
- La Fase 8 añade `compute_inspection_roi` a `image_processing.py` (ROI centrada por defecto, desplazable o fija) y guarda la calibración del fondo en `sessions/calibration/`.
- La Fase 7 añade `software/result_overlay.py` para que la superposición sea reutilizable en la Fase 8, y no crea un `software/camera.py` nuevo: la cámara ya existe desde la Fase 3.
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
| FastAPI | 0.165.0 | API local para la app web (Fase 9) |
| Uvicorn | 0.55.0 | Servidor ASGI con HTTPS |
| python-multipart | 0.0.34 | Recepción de imágenes `multipart/form-data` |
| cryptography | 51.0.0 | CA y certificados HTTPS locales |
| pytest | 9.2.0 | Pruebas automatizadas |
| httpx | 0.29.0 | Cliente de pruebas de FastAPI |
| Tkinter | Tk 8.6 | Diálogos de selección de archivos en `scripts/` (incluido con Python) |

Frontend (Node.js **24.22.0** / npm 11.19.1 verificados; requiere Node ≥ 22.12), versiones en [frontend/package.json](frontend/package.json): React 19.3, TypeScript 6.0, Vite 8.4, Vitest 5.1, Testing Library y jsdom (solo pruebas). `npm install` no reporta vulnerabilidades.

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
| Clasificar una foto | `python -m scripts.classify_image --image "C:\Fotos\tapa 001.jpg" [--model models/modelo_taparroscas.keras] [--show] [--json] [--no-log]` |
| Elegir la foto con un diálogo | `python -m scripts.classify_image --select --show` |
| Clasificar una carpeta | `python -m scripts.classify_folder --source "C:\Fotos\Taparroscas" [--recursive] [--output-dir ruta]` |
| Medir el rendimiento | `python -m scripts.benchmark_inference [--image foto.jpg] [--repetitions 200] [--untrained-architecture]` |
| Inspección en vivo sin modelo (presencia y conteo) | `python -m scripts.live_inspection --camera 0 --presence-only --calibrate` |
| Inspección en vivo con el modelo | `python -m scripts.live_inspection --camera 0 --calibrate [--model ruta] [--window 5] [--strategy median] [--roi x,y,w,h]` |
| Inspección sobre un video | `python -m scripts.live_inspection --video "C:\Videos\tapas.mp4" --calibrate [--no-display]` |
| Compilar la app web | `cd frontend; npm install; npm run build` |
| Certificados HTTPS locales | `python -m scripts.generate_certs [--ip 192.168.1.50] [--new-ca]` |
| Instalar la CA en el iPhone | `python -m scripts.generate_certs --serve-ca` |
| Iniciar la app web (verifica todo) | `iniciar_web.bat` |
| Backend directo | `python -m backend.main [--http --host 127.0.0.1] [--port 8000]` |
| Backend en desarrollo | `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000` |
| Frontend con recarga en caliente | `cd frontend; npm run dev` |
| Pruebas del frontend | `cd frontend; npm test` |
| Pruebas automatizadas | `python -m pytest -v` |
| Prueba con cámara real | `python -m pytest -m hardware` |

Controles de `live_inspection`: **Espacio** pausa · **F** calibrar fondo · **R** ROI · **C** evidencia · **S** resumen · **Q/Esc** salir.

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

`python -m pytest` → **496 pruebas aprobadas**, 0 fallidas (1 prueba de hardware excluida por defecto). `cd frontend; npm test` → **29 pruebas aprobadas** (Vitest). Detalle de la Fase 9 en [docs/pruebas_web.md](docs/pruebas_web.md).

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
| `test_model_loader.py` | 20 | Carga válida (resolución leída del modelo), modelo y metadatos inexistentes, modelo no entrenado y metadatos de la Fase 5 rechazados, mapeo, umbral, archivo, estrategia, entrada y margen incompatibles, umbral contradictorio, JSON dañado, modelo corrupto, formato no `.keras`, sin Rescaling, caché con `compile=False` |
| `test_predict.py` | 42 | TRUE/FALSE, ruta y matriz equivalentes, rutas con espacios y acentos, preprocesamiento idéntico al del entrenamiento, BGR→RGB, normalización una sola vez, gris y transparencia, imágenes inválidas (inexistente, formato, dañada, vacía, pequeña, NaN, tipo, canales), modelo no disponible o no entrenado, salidas NaN, infinitas, fuera de rango o con forma incorrecta, falta de memoria, límite del umbral, zona de revisión, modelo cargado una vez, pesos y archivos intactos, importación sin TensorFlow, benchmark |
| `test_prediction_result.py` | 11 | Mapeo de clases, límite del umbral, revisión, errores sin clasificación inventada, estados inválidos, JSON con `null` |
| `test_prediction_logger.py` | 7 | CSV y JSONL, sin duplicados entre sesiones, desactivable, error de escritura, sin fotos, exportación, separación de la evaluación |
| `test_presence_detector.py` | 15 | ROI vacía, tapa clara y oscura, tapa deformada, objeto pequeño, borde, múltiples objetos, cambio moderado y brusco de luz, calibración rechazada por movimiento o pocos fotogramas, guardar/cargar, ROI configurable |
| `test_prediction_stabilizer.py` | 11 | Decisiones consistentes, predicción aislada, inconsistencias alrededor del umbral, ventana incompleta, no mezclar inspecciones, 4 estrategias, parámetros inválidos |
| `test_inspection_manager.py` | 19 | ROI vacía, tapa buena y mala, permanencia prolongada, retirada y segunda tapa, hueco breve, predicciones inconsistentes, aparición breve, presencia insuficiente, retirada antes de terminar, error de inferencia, modelo no disponible, imágenes inválidas, tiempo excedido, movimiento, tiempo real frente a fotogramas, pausa, solo presencia, recalibrar durante una inspección |
| `test_realtime_classifier.py` | 17 | Integración completa con fuente simulada y modelo sintético: conteo, sin calibrar, desconexión de cámara, modelo inexistente o no entrenado, cierre durante una inspección, evidencia, recalibración, pausa, calibración reutilizada, solo presencia, no mezcla de resultados, tiempo del video, CLI con video y sin modelo, dibujo sobre una copia |
| `test_session_manager.py` | 9 | Carpeta y configuración, no sobrescritura, CSV/JSONL idempotentes, porcentajes sobre decisiones válidas, sin porcentajes inventados, evidencia bajo demanda, sesión deshabilitada, errores de escritura |
| `test_performance_monitor.py` | 5 | FPS con reloj simulado, sin datos, ventana deslizante, estadísticas, inspecciones/min ≠ FPS |
| `test_web_backend.py` | 31 | API FastAPI: arranque sin modelo, health y model-info, cabeceras, CORS cerrado, frontend servido, validación de formato/tamaño/dimensiones, foto buena=TRUE y mala=FALSE, sin modelo nunca "mala", mismo score que el clasificador de la Fase 7, sesión (sin calibrar, ROI vacía, conteo único, resultado mantenido, retirada temprana, solo presencia, cambio de orientación, independencia, 404, cierre), sin guardar imágenes, caducidad, concurrencia (503), error interno sin detalles |
| `test_web_certs.py` | 10 | CA y certificado del servidor (SAN, EKU, validez ≤ 398 días, firma), reutilización de la CA, IP pública rechazada, claves nunca impresas, IP privadas |
| `test_batch_classification.py` | 18 | Lote con imágenes válidas, dañadas y otros archivos; recursivo; originales intactos; modelo cargado una vez; sin accuracy; CLI de lote e imagen (JSON, texto, rutas con espacios, código de salida, modelo pendiente, selector cancelado, filtros del diálogo); superposición sobre una copia con el color del estado |

Las pruebas de las Fases 7 y 8 usan modelos **sintéticos** y escenas generadas; no son evidencia de precisión. Las de la Fase 8 cubren los 18 escenarios del enunciado.

Las pruebas de la Fase 7 usan un modelo **sintético** cuyo score depende solo del brillo; no son evidencia de precisión.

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

Fase 7, con el proyecto real (sin modelo entrenado):
- `python -m scripts.classify_image --image "...\tapa prueba.png"` → `MODELO_NO_DISPONIBLE`, `FALSE (no aprobada por problema operativo; NO es un defecto confirmado)` y `CLASIFICACIÓN REAL PENDIENTE` (salida 1).
- `--image "C:\no existe\tapa 1.jpg"` → `IMAGEN_INVALIDA: No existe el archivo` y `--image README.md` → `Formato no compatible '.md'` (salida 1).
- `python -m scripts.benchmark_inference --untrained-architecture --repetitions 100` → ver la tabla de la sección Fase 7. Con oneDNN activado, la inferencia tardaba ≈2 580 ms por imagen.

Fase 8 (2 de diciembre de 2026, cámara integrada, DSHOW 1280×720, escena quieta frente a la cámara sin tapa):
- `python -m scripts.live_inspection --camera 0 --presence-only --calibrate --no-display --max-seconds 15 --no-session` → fondo calibrado (ruido 0.8); 151 fotogramas; **≈9.9 FPS reales** (la cámara anuncia 30); detector de presencia 2.5 ms de media (p95 4.8 ms); fotograma completo 99 ms (dominado por la espera de la cámara); **0 ciclos de presencia** (sin falsas detecciones).
- `python -m scripts.live_inspection --camera 0 --no-display` → `NO SE PUEDE INICIAR LA INSPECCIÓN: Modelo no disponible` y sugerencia de usar `--presence-only` (salida 1).
- Video **sintético** con tapas simuladas y un modelo sintético: 3 inspecciones para 3 tapas, aparición breve ignorada. No es evidencia de precisión.
- **No se ha probado con taparroscas físicas** ni con la ventana y las teclas en vivo: ver [docs/protocolo_inspeccion.md](docs/protocolo_inspeccion.md).

Fase 9 (2 de diciembre de 2026, solo en la PC; **sin iPhone ni taparroscas físicas**):
- Backend HTTPS real en el puerto 8000 con la CA local: la cadena y el nombre se validan correctamente en `https://localhost:8000` y en la IP de la red local; un cliente sin la CA es rechazado.
- `/api/health` y `/api/model-info` informan "No existe un modelo entrenado"; una foto **sintética** recibe `MODEL_UNAVAILABLE` con `label`/`class_id` nulos; un archivo de texto recibe 415.
- Sesión con fotogramas sintéticos 1280×720: calibración correcta (ROI `[424, 144, 432, 432]`), sin falsas detecciones con el fondo vacío, 0 conteos sin modelo; latencia local por petición ≈11 ms (sin red Wi-Fi ni CNN: no representa el uso real).
- Interfaz en el navegador integrado (375×812 vertical y 812×375 horizontal): sin desplazamiento horizontal; sin cámara disponible muestra "CÁMARA NO DISPONIBLE" y la alternativa de foto. Esta prueba encontró y corrigió un fallo: tras un error de cámara, el aviso tapaba el resultado de la foto.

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

### Fase 7 – Clasificación individual (motor de inferencia)
- `model_loader.py`, `predict.py` (`TaparroscaClassifier`), `prediction_result.py`, `prediction_logger.py` y `result_overlay.py`.
- Scripts `classify_image` (con `--select`, `--show` y `--json`), `classify_folder` (exporta CSV y JSON) y `benchmark_inference`.
- Configuración en `config.py`: estados de inspección, margen de revisión (desactivado), validación, historial, visualización y benchmark. La entrada, el umbral, el mapeo y la estrategia se leen del modelo y sus metadatos.
- **Rendimiento:** las optimizaciones oneDNN de TensorFlow hacían cada inferencia ≈400 veces más lenta en esta CPU (≈2.5 s frente a ≈6 ms). Se desactivan por defecto en `software/__init__.py`.
- **Corrección en la Fase 6:** `promote_model` verificaba el modelo con la forma de entrada de `config.py`. Ahora usa la del modelo, para no fallar si se entrena con otra resolución.
- Durante las pruebas se corrigió el orden de las comprobaciones: con el modelo ausente, el lote informaba "imagen inválida" en lugar de "modelo no disponible". Ahora se verifica primero el modelo.
- La franja de texto de `--show` se coloca encima de la imagen para no tapar la taparrosca.

### Fase 8 – Clasificación en tiempo real
- Módulos `presence_detector`, `prediction_stabilizer`, `inspection_result`, `inspection_manager`, `session_manager`, `performance_monitor` y `realtime_classifier`, y el script `live_inspection` (cámara o video, `--presence-only`).
- Parámetros provisionales en `config.py`: ROI, presencia, histéresis, estabilización, tiempos y registro.
- Fallos corregidos gracias a las pruebas: los valores por defecto ligados a `config` al importar impedían redirigir las sesiones en las pruebas (ahora se resuelven al ejecutar); una inspección cerrada dos veces dejaba la máquina bloqueada; el resumen fallaba en el modo de solo presencia (sin modelo); y con `--no-session` el resumen y los FPS no se mostraban.
- Decisión: tras calibrar el fondo se exigen 300 ms de ROI vacía antes de aceptar la primera tapa, igual que entre dos tapas.

### Fase 9 – Aplicación web móvil con backend local
- Primero se exploró una interfaz de escritorio CustomTkinter; al definirse la especificación web se descartó y quedó solo en la rama local `wip/interfaz-escritorio-descartada`.
- Backend FastAPI (`backend/`) que reutiliza `TaparroscaClassifier`, `PresenceDetector`, `InspectionManager` y `PredictionStabilizer` con fotogramas enviados por el navegador (sin `cv2.VideoCapture`), una sesión por celular y calibración en memoria.
- Frontend React + TypeScript + Vite (`frontend/`), una sola pantalla, cámara trasera con `getUserMedia`, envío cada ~500 ms con una sola petición activa, descarte de respuestas viejas y alternativa de foto.
- HTTPS con CA local (`scripts/generate_certs.py`) sin tocar el almacén de Windows; `iniciar_web.bat` verifica sin instalar nada.
- Mejoras en módulos existentes: `train.py` admite detenerse de forma controlada (`StopRequest`, estado `interrumpido`) y parámetros de tamaño/semilla/paciencia; `evaluate.py` usa el tamaño de entrada del modelo; `realtime_classifier.py` acepta ROI y umbral configurables; `software/app.py` pasa a iniciar el backend web.
- Fallos corregidos gracias a las pruebas: sin modelo, una tapa aparecía como "ANALIZANDO" (ahora indica que no hay modelo); tras un error de cámara, el aviso ocultaba el resultado de la foto; las sesiones no renovaban su actividad al calibrar.

## Hoja de ruta
- [x] Fase 1. Planeación.
- [x] Fase 2. Entorno de desarrollo.
- [ ] Fase 3. Cámara. *(implementación completa; falta validación manual)*
- [ ] Fase 4. Dataset. *(implementación completa; faltan validación manual y dataset real)*
- [x] Fase 5. Construcción de la CNN.
- [ ] Fase 6. Entrenamiento y evaluación.
- [ ] Fase 7. Clasificación individual. *(motor implementado y probado; falta un modelo entrenado)*
- [ ] Fase 8. Clasificación en tiempo real. *(implementada y probada por simulación; faltan validación física y modelo entrenado)*
- [ ] Fase 9. Aplicación web móvil con backend local. *(implementada y probada técnicamente; falta validación en iPhone real y modelo entrenado)*
- [ ] Fase 10. Pruebas finales, optimización y documentación.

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
- La CNN binaria clasifica la imagen completa: no localiza defectos ni confirma que haya una taparrosca. Un fondo vacío u otro objeto también recibiría un score.
- El score sigmoide no es una certeza: `calibrated_confidence` queda en `null` mientras no se verifique la calibración.
- Los conteos de `classify_folder` sobre fotos sin etiqueta no miden exactitud.
- El tiempo medido es la capacidad de cómputo de la PC, no el ritmo de una línea de producción.
- Tiempo real: la sustracción de fondo supone cámara fija, fondo uniforme e iluminación estable; los umbrales de área, tiempos y dispersión son provisionales.
- Las tapas deben pasar de una en una con la ROI vacía entre ellas; una tapa del mismo tono que el fondo puede no detectarse.
- La cámara integrada entrega ≈10 FPS con DSHOW; con 5 fotogramas de histéresis, confirmar la presencia o la ausencia tarda ≈0.5 s.
- `live_inspection` es una ventana OpenCV de diagnóstico; la interfaz definitiva es la app web (Fase 9).
- App web: no se ha probado en un iPhone real. La latencia por Wi-Fi, el comportamiento de Safari (permisos, pantalla bloqueada, orientación) y la instalación de la CA están documentados pero sin verificar.
- Los parámetros de inspección web (2 envíos para confirmar presencia o retirada, ventana de 3 predicciones, ~2 envíos/s) son provisionales; la cámara del celular en mano mueve el fondo y puede requerir un soporte fijo.
- El backend no tiene autenticación: debe usarse solo en una red privada de confianza con la regla de firewall limitada al perfil Privado.
- La CA local tiene validez de 10 años y el certificado del servidor de 397 días; si la IP de la PC cambia hay que regenerar el certificado.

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

**Fase 7 – Comprobación real** (cuando exista el modelo promovido):
- `python -m scripts.classify_image --select --show` con fotos nuevas de tapas buenas y malas que no estén en el dataset, y documentar los ejemplos reales.
- `python -m scripts.benchmark_inference --image <foto real>` con el modelo entrenado.
- Decidir con el análisis de errores de validación si se justifica una zona de revisión (`review_margin`).

**Fase 8 – Validación física** (no requiere modelo para la prueba A):
- Ejecutar la prueba A de [docs/protocolo_inspeccion.md](docs/protocolo_inspeccion.md) con el montaje definitivo y tapas físicas; ajustar los umbrales de presencia y tiempos en `config.py` si hace falta.
- Comprobar en vivo la ventana y las teclas Espacio/F/R/C/S/Q.
- Cuando exista el modelo promovido: prueba B con tapas etiquetadas por una persona y documentar los resultados reales.

**Fase 9 – Validación con el iPhone** (requiere el dispositivo; ver [docs/pruebas_web.md](docs/pruebas_web.md)):
- Instalar y confiar la CA, crear la regla de firewall y abrir `https://IP:8000` en Safari.
- Verificar cámara trasera, permisos, calibración, orientación vertical/horizontal, pantalla bloqueada y reconexión.
- Medir latencia y envíos por segundo por Wi-Fi; ajustar `WebInspectionParams` si hace falta.
- Con el modelo promovido: inspeccionar tapas físicas etiquetadas por una persona y documentar los resultados reales.

**Fase 10 – Pruebas finales, optimización y documentación**: no iniciada; requiere autorización.
