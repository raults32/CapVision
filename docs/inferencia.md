# Inferencia: cómo la red decide sobre una taparrosca nueva

Este documento explica la Fase 7: cómo se carga el modelo entrenado, cómo se prepara una fotografía nueva y cómo se convierte la salida de la red en APROBADA o NO APROBADA. La arquitectura está en [red_neuronal.md](red_neuronal.md), el entrenamiento en [entrenamiento.md](entrenamiento.md) y la evaluación en [evaluacion.md](evaluacion.md).

> **Estado actual:** el motor de inferencia está implementado y probado técnicamente con un modelo **sintético** que solo responde al brillo. **No existe todavía un modelo entrenado con taparroscas reales**, así que la clasificación real está pendiente. Ningún score de este documento proviene del modelo del proyecto; todos son ejemplos.

## Comandos

```powershell
python -m scripts.classify_image --image "C:\Fotos\tapa 001.jpg"
python -m scripts.classify_image --image "C:\Fotos\tapa 001.jpg" --model "models/modelo_taparroscas.keras" --show
python -m scripts.classify_image --select --json
python -m scripts.classify_folder --source "C:\Fotos\Taparroscas" [--recursive] [--output-dir ruta]
python -m scripts.benchmark_inference [--image foto.jpg] [--repetitions 200]
python -m scripts.benchmark_inference --untrained-architecture
```

Desde Python:

```python
from software.predict import TaparroscaClassifier

classifier = TaparroscaClassifier(model_path="models/modelo_taparroscas.keras")
result = classifier.predict_image("captura.jpg")      # o classifier.predict_array(frame_bgr)
print(result.status, result.approved, result.score_good, result.threshold)
```

## Arquitectura del motor

```text
foto.jpg ─► validación del archivo ─► decodificación (IMREAD_COLOR, como en el dataset)
         ─► validación de la matriz ─► advertencias de brillo y enfoque
         ─► prepare_for_model (ROI, cuadrado sin deformar, redimensionado, BGR→RGB)
         ─► lote (1, alto, ancho, 3) float32 en [0, 255]
         ─► CNN (Rescaling 1/255 … sigmoide) ─► score s ∈ [0, 1]
         ─► s ≥ umbral ? APROBADA (TRUE) : NO_APROBADA (FALSE)
         ─► PredictionResult ─► terminal / JSON / ventana / historial
```

| Módulo | Responsabilidad |
|---|---|
| `software/model_loader.py` | Verifica que existan el modelo y sus metadatos, que el modelo esté entrenado, y que la entrada, la salida, el mapeo, el umbral y la estrategia sean coherentes. Carga con `compile=False` y guarda el modelo en caché. |
| `software/predict.py` | `TaparroscaClassifier`: valida, preprocesa, predice, interpreta y mide tiempos. |
| `software/prediction_result.py` | `PredictionResult`: resultado estructurado y estados de inspección. |
| `software/prediction_logger.py` | Historial `reports/predictions/predictions.csv` y `.jsonl`; exportación CSV/JSON. |
| `software/result_overlay.py` | Copia anotada de la imagen con el color del estado. |
| `scripts/classify_image.py`, `classify_folder.py`, `benchmark_inference.py` | Programas de terminal. |

## 1. Entrenamiento frente a inferencia

| | Entrenamiento (Fase 6) | Inferencia (Fase 7) |
|---|---|---|
| Objetivo | Ajustar los pesos | Usar los pesos ya ajustados |
| Datos | Imágenes etiquetadas de `train` y `validation` | Una foto nueva sin etiqueta |
| Pasos | Propagación hacia adelante + pérdida + retropropagación + Adam | Solo propagación hacia adelante |
| Dropout y aumento de datos | Activos (solo en `train`) | Desactivados |
| Pesos | Cambian en cada lote | **No cambian** |

Ejemplo: al entrenar, una tapa perforada con s = 0.8 produce una pérdida alta y los pesos se corrigen. En inferencia, la misma imagen solo produce s = 0.8 y una decisión; nada se corrige. La prueba `test_modelo_se_carga_una_vez_y_no_cambian_los_pesos` lo comprueba.

## 2. Propagación hacia adelante

La imagen recorre la red capa por capa:

1. **Rescaling:** cada píxel x ∈ [0, 255] pasa a x/255 ∈ [0, 1].
2. **Conv2D + ReLU:** cada filtro 3×3 calcula `ReLU(Σ w·x + b)` en cada posición y responde a bordes, arcos o texturas. Un borde roto de la tapa activa filtros distintos que un borde continuo.
3. **MaxPooling:** conserva la respuesta máxima de cada bloque 2×2.
4. Tras tres bloques, **GlobalAveragePooling** resume cada uno de los 128 mapas en un número.
5. **Dense 64 + ReLU** combina esos 128 rasgos.
6. **Dense 1 + sigmoide** produce el score `s = σ(z) = 1 / (1 + e^(−z))`.

Con la entrada de 128×128 se realizan unos 330 millones de operaciones de punto flotante por imagen (≈165 millones de multiplicaciones-suma), casi todas en las convoluciones.

## 3. Carga de un modelo entrenado

`ModelLoader` no confía en el archivo: lo verifica.

- El archivo `.keras` y `metadata.json` existen.
- Los metadatos dicen `trained: true` e incluyen el estado `entrenado`. Si no, se lanza `ModelNotTrainedError`. El `metadata.json` actual del repositorio (Fase 5, `trained: false`) **nunca** habilita la clasificación.
- El mapeo es `{"buenas": 1, "malas": 0}`, igual al de `config.py`.
- El umbral es finito y está en (0, 1), y coincide en `metadata.json`, `class_mapping.json` y `evaluation_summary.json`.
- La entrada del modelo es `(None, alto, ancho, 3)` y coincide con los metadatos. La salida es `(None, 1)` con sigmoide y existe la capa `Rescaling`.
- Un archivo dañado produce `CorruptModelError`, no un fallo silencioso.

Se usa `compile=False` porque la inferencia no necesita optimizador ni pérdida: así carga más rápido y no depende de objetos de entrenamiento. El modelo se guarda en una caché indexada por ruta, tamaño y fecha. Dos clasificadores, o mil predicciones, usan el **mismo** objeto en memoria. Si el archivo cambia, se vuelve a cargar.

## 4. Pesos y sesgos aprendidos

Los 101 569 parámetros (pesos `w` y sesgos `b`) **son** el conocimiento del modelo. La arquitectura sin ellos solo produce valores cercanos a 0.5, sin significado. Por eso:

- el archivo `.keras` contiene arquitectura y pesos juntos;
- se registra su hash SHA-256 (`ModelInfo.file_sha256`) para saber exactamente qué versión clasificó;
- `models/versions/` conserva los modelos promovidos anteriores.

## 5. Preprocesamiento

Debe ser **idéntico** al del entrenamiento. Si no, la red recibe imágenes distintas a las que aprendió. Por eso no se duplica: la inferencia usa las mismas funciones que `data_pipeline.load_image`.

| Paso | Valor | De dónde sale |
|---|---|---|
| Lectura | `cv2.imdecode(..., IMREAD_COLOR)` (admite rutas con acentos) | `dataset_manager.read_image` |
| Gris | Se replica en 3 canales | `IMREAD_COLOR` / `bgr_to_rgb` |
| Transparencia | Se descarta el canal alfa (se advierte en matrices BGRA) | Igual que al leer el dataset |
| ROI | Recorte opcional `--roi x,y,w,h` | Como en los manifiestos |
| Relación de aspecto | `pad` (bandas negras) o `crop`, sin deformar | `metadata.json → preprocessing.aspect_strategy` |
| Tamaño | `alto × ancho` del modelo, `INTER_AREA` al reducir | `model.input_shape` (no se supone 128) |
| Color | BGR → RGB | `prepare_for_model` |
| Tipo y rango | `float32` en [0, 255] | Igual que `make_dataset` |
| Normalización | **Solo** dentro del modelo (`Rescaling 1/255`) | Nunca se divide entre 255 fuera |
| Lote | `(1, alto, ancho, 3)` | `np.expand_dims` |
| Aumento de datos | Ninguno | — |

`test_preprocesamiento_identico_al_entrenamiento` compara, píxel a píxel, la entrada de la inferencia con la del pipeline de entrenamiento en imágenes horizontales, verticales y cuadradas.

Ejemplo de doble normalización: si se dividiera entre 255 antes del modelo, una tapa blanca llegaría a la red como 0.004 en vez de 1.0, y el modelo la vería casi negra. La prueba `test_normalizacion_una_sola_vez` detecta ese error.

## 6. La función sigmoide

`σ(z) = 1 / (1 + e^(−z))` comprime cualquier número real en (0, 1):

| z | σ(z) |
|---|---|
| −4 | 0.018 |
| 0 | 0.500 |
| 2 | 0.881 |
| 4 | 0.982 |

En este proyecto, `s` es el score de **tapa buena**. El campo `score_bad = 1 − s` solo es su complemento; no es una segunda salida de la red.

## 7. Umbral de clasificación

```
approved = score >= threshold
```

El umbral **no se elige aquí**. Es el que la Fase 6 seleccionó con el conjunto de validación (criterio `max_fpr`: ≤ 5 % de defectuosas aprobadas, rechazando el menor número de buenas) y que `--promote` guardó en `metadata.json`. Si los metadatos indican que el umbral no proviene de esa optimización, el resultado incluye una advertencia.

Ejemplo con un umbral hipotético de 0.72:
- s = 0.93: APROBADA;
- s = 0.72: APROBADA (el límite se aprueba);
- s = 0.7199: NO APROBADA.

## 8. Resultado booleano y estados de inspección

| Estado | ¿Predicción? | `approved` | Significado |
|---|---|---|---|
| `APROBADA` | Sí | **TRUE** | s ≥ umbral |
| `NO_APROBADA` | Sí | FALSE | s < umbral: el modelo la considera mala |
| `REQUIERE_REVISION` | Sí | FALSE | s dentro de la zona de incertidumbre (si está activada) |
| `IMAGEN_INVALIDA` | No | FALSE | archivo inexistente, formato no compatible, dañado, vacío, menor de 32 px, tipo o canales inválidos |
| `MODELO_NO_DISPONIBLE` | No | FALSE | falta el modelo, no está entrenado o es incompatible |
| `ERROR_DE_INFERENCIA` | No | FALSE | salida NaN, infinita, fuera de [0, 1], forma incorrecta o falta de memoria |

Los tres últimos son **problemas operativos**. La decisión segura es no aprobar, pero **no** son defectos confirmados: el resultado no tiene clase ni score, y `error_message` explica el motivo. Las advertencias de brillo o enfoque (umbrales de la Fase 4) acompañan una predicción sin cambiarla: una foto oscura no es una tapa defectuosa.

## 9. Incertidumbre del modelo

- Un score de 0.95 **no** garantiza un 95 % de acierto. La sigmoide no está necesariamente calibrada. La tabla de calibración de la Fase 6 lo comprueba con datos, y mientras no se verifique, `calibrated_confidence` permanece en `null`.
- Los scores cercanos al umbral son los más frágiles. Se puede activar una **zona de revisión**: `--review-margin 0.05`, `config.REVIEW_MARGIN` o `review_margin` en los metadatos. Con un umbral de 0.72, todo score entre 0.67 y 0.77 quedaría en `REQUIERE_REVISION`. Viene **desactivada**: solo debe activarse si el análisis de errores de validación muestra que los errores se concentran cerca del umbral.
- Una tapa distinta a todas las vistas al entrenar (otro color, otra luz) puede recibir un score alto o bajo **con aparente seguridad**. La red no sabe que no sabe.

## 10. Clasificación frente a detección de objetos

| | Clasificación (este proyecto) | Detección de objetos |
|---|---|---|
| Pregunta | ¿La imagen completa corresponde a una tapa buena? | ¿Dónde hay objetos y de qué tipo? |
| Salida | Un número | Cajas con coordenadas y clases |
| Entrenamiento | Fotos con una etiqueta | Fotos con cajas anotadas |

Por eso la ventana de `--show` solo dibuja un marco en el borde de **toda** la imagen y una franja de texto encima: nunca un recuadro que sugiera dónde está el defecto. La red no lo sabe.

**Limitación importante:** la CNN binaria **no puede garantizar que haya una taparrosca** en la imagen. Una foto del fondo vacío, de una mano o de otro objeto recibirá igualmente un score y una decisión, porque el modelo no fue entrenado ni evaluado para reconocer esos casos. Solo se advierte si la imagen es completamente uniforme. La detección de presencia se abordará al integrar la cámara (Fase 8).

## 11. Tiempo de inferencia

Cada resultado incluye tres tiempos medidos con `time.perf_counter()`:
- `preprocessing_time_ms`: ROI, cuadrado, redimensionado y BGR→RGB;
- `inference_time_ms`: solo la red (`predict_on_batch`);
- `total_processing_time_ms`: desde que se recibe la ruta, incluida la lectura del archivo, la validación y la calidad.

La **primera** predicción es más lenta porque TensorFlow inicializa sus estructuras internas. Por eso el benchmark calienta el modelo antes de medir y la carga del modelo nunca se suma a cada inferencia.

## 12. Rendimiento computacional

`scripts/benchmark_inference.py` mide la carga, la primera inferencia y, tras el calentamiento, la media, mediana, p95, mínimo y máximo de la decodificación, el preprocesamiento, la inferencia y el total. Guarda el resultado en `reports/benchmark/`.

**Medición real** (2 de diciembre de 2026; Intel Core i5-10210U, CPU, Windows 11, TensorFlow 2.22). Se usó `--untrained-architecture` porque aún no hay modelo entrenado, con 100 repeticiones sobre una matriz de 1280×720:

| ms | media | mediana | p95 | mín | máx |
|---|---|---|---|---|---|
| Preprocesamiento | 5.06 | 4.63 | 7.65 | 3.34 | 12.10 |
| Inferencia | 6.32 | 5.83 | 8.13 | 4.34 | 20.62 |
| Total por imagen | 11.37 | 10.37 | 17.07 | 7.87 | 24.97 |

La carga del modelo tardó 107 ms y la primera inferencia 98.6 ms. El costo de cómputo es el de la red del proyecto, que hace las mismas operaciones entrenada o sin entrenar, pero debe repetirse con el modelo real.

**Hallazgo:** con las optimizaciones oneDNN de TensorFlow activadas, la misma inferencia tardaba **≈2 580 ms**, unas 400 veces más. Medido con `predict`, `predict_on_batch`, `model(x)` y `tf.function`; se aisló en la capa Conv2D. Por eso `software/__init__.py` define `TF_ENABLE_ONEDNN_OPTS=0` antes de importar TensorFlow. Para reactivarlas, se define `TF_ENABLE_ONEDNN_OPTS=1` en el entorno. Las convoluciones del entrenamiento (Fase 6) usan las mismas operaciones, así que probablemente también se aceleran; eso no se ha medido todavía.

**Capacidad teórica frente a línea real.** ≈ 88 imágenes/s es lo que la CPU puede calcular de una en una. Una línea de producción además debe capturar la foto, esperar a que la tapa esté quieta y centrada, y accionar un separador. Su ritmo real lo limitarán esas etapas, y se medirá en las fases 8 y 10.

## 13. Limitaciones de la clasificación binaria

- Solo dos respuestas: no distingue el tipo de defecto (perforación, grieta…). Ese dato es auxiliar en los metadatos.
- No sabe si hay una tapa, si hay dos, o si está fuera de la región de inspección.
- Su validez se limita a las condiciones del dataset: mismo montaje, iluminación, fondo, colores y modelos de tapa. Un cambio de cámara o de luz requiere volver a evaluar.
- El umbral equilibra dos errores. Bajarlo aprueba más defectuosas; subirlo rechaza más buenas. No existe un umbral sin errores.
- Los conteos de `classify_folder` (aprobadas y no aprobadas) **no** miden exactitud: las fotos no tienen etiqueta. La exactitud solo se mide con `software.evaluate` y el conjunto de prueba.
- Un modelo `experimental` no cumple los criterios provisionales de la Fase 6. Ningún estado implica aptitud industrial.

## 14. Integración futura con la cámara en tiempo real (Fase 8)

El motor ya está preparado para reutilizarse:

```python
classifier = TaparroscaClassifier()          # se carga una vez al iniciar
ok, frame = camera.read()                    # BGR de CameraManager (Fase 3)
result = classifier.predict_array(frame, roi=roi)
logger.log(result)
```

Pendiente para la Fase 8:
- detectar que hay una tapa presente y quieta antes de clasificar;
- no contar varias veces la misma tapa;
- decidir cuántos fotogramas promediar;
- mantener la ventana fluida mientras la red trabaja;
- medir el ritmo real del sistema completo.

## Historial de predicciones

`reports/predictions/predictions.csv` y `predictions.jsonl` guardan, por cada clasificación:
- identificador único, fecha, nombre y ruta de la imagen;
- versión del modelo, clase, scores, umbral y decisión;
- estado, tiempos, advertencias y errores.

Cada registro lleva `record_type = "prediccion_operativa"`. Son registros de uso, **no** resultados de evaluación (esos están en `experiments/<run>/evaluation/`). No se guardan fotografías. Un mismo `prediction_id` no se registra dos veces. Se desactiva con `--no-log` o con `config.PREDICTION_LOG_ENABLED = False`. La carpeta no se sube a Git porque contiene rutas locales.
