# Mapa del código de CapVision

¿Dónde está cada parte? Busca la pregunta y abre el archivo en la línea indicada.
En VS Code puedes usar **Ctrl+P** y escribir el archivo, o **Ctrl+Shift+F** y buscar el
título en MAYÚSCULAS (por ejemplo `SECCIÓN 2` o `PASO 6`).

## El recorrido de una foto

```
FOTO ─► 1. Preprocesamiento ─► 2. CNN ─► 3. Decisión ─► BUENA / MALA
        (ROI, gris, CLAHE,      (Conv +    (mediana de 3
         recorte, Sobel)         MaxPool)   y umbral 0.75)
```

## 0. El algoritmo que usa CapVision

**Red neuronal convolucional (CNN) con aprendizaje supervisado**, entrenada con
**retropropagación + optimizador Adam** para minimizar la **entropía cruzada binaria**.
Busca `ALGORITMO` con Ctrl+Shift+F para ver las dos partes clave.

| Parte del algoritmo | Archivo y línea | Qué buscar |
|---|---|---|
| Resumen de la arquitectura (todas las capas) | [software/model.py:1](../software/model.py#L1) | docstring del inicio |
| Arquitectura de la CNN (capas Conv + MaxPool + Dense) | [software/model.py:59](../software/model.py#L59) | `build_model` |
| Regla de aprendizaje: Adam + entropía cruzada binaria | [software/model.py:129](../software/model.py#L129) | `ALGORITMO DE APRENDIZAJE` |
| Donde se ejecuta (retropropagación, época por época) | [software/train.py:390](../software/train.py#L390) | `CORRE EL ALGORITMO` |
| Donde se usa ya entrenado para decidir | [software/predict.py:280](../software/predict.py#L280) | `interpret` |

## 1. Datos: las 263 fotos

| ¿Qué busco? | Archivo y línea | Qué buscar |
|---|---|---|
| Fotos originales | `dataset/buenas/` y `dataset/malas/` | |
| Proporción 70 / 15 / 15 | [software/config.py:81](../software/config.py#L81) | `SPLIT_RATIOS` |
| Quién reparte en 182 / 41 / 40 | [software/dataset_split.py:165](../software/dataset_split.py#L165) | `DIVISIÓN DEL DATASET` |
| Listas resultantes | `dataset/splits/train.csv`, `validation.csv`, `test.csv` | |

## 2. Preprocesamiento: [software/preprocessing.py](../software/preprocessing.py)

| ¿Qué busco? | Línea | Qué buscar |
|---|---|---|
| Recuadro de inspección (ROI) | [45](../software/preprocessing.py#L45) | `SECCIÓN 1` |
| Escala de grises | [107](../software/preprocessing.py#L107) | `a_gris` |
| **CLAHE** (contraste por zonas) | [118](../software/preprocessing.py#L118) | `SECCIÓN 2` · `aplicar_clahe` |
| **Filtro Sobel** (bordes) | [133](../software/preprocessing.py#L133) | `SECCIÓN 3` · `bordes_sobel`, `canales_de_bordes` |
| Recorte automático de la tapa | [159](../software/preprocessing.py#L159) | `SECCIÓN 4` · `focus_cap_square` |
| Recorte con la caja del detector (en vivo) | [257](../software/preprocessing.py#L257) | `square_around_box` |
| **Todo el proceso junto, paso a paso** | [276](../software/preprocessing.py#L276) | `SECCIÓN 5` · `preprocess_cap_image` |
| Aumento de datos (zoom, brillo, espejo) | [software/augmentation.py:48](../software/augmentation.py#L48) | `AUMENTO DE DATOS` |

## 3. La red neuronal (CNN): [software/model.py](../software/model.py)

| ¿Qué busco? | Línea | Qué buscar |
|---|---|---|
| Construcción de la red | [59](../software/model.py#L59) | `build_model` |
| Capas convolucionales (parte bioinspirada) | [91](../software/model.py#L91) | `CAPAS CONVOLUCIONALES` |
| Neurona de salida (sigmoide) | [102](../software/model.py#L102) | `SALIDA` |
| Optimizador Adam y función de pérdida | [121](../software/model.py#L121) | `compile_model` · `APRENDIZAJE` |

## 4. Entrenamiento: [software/train.py](../software/train.py)

Todo está en `train_model` ([línea 279](../software/train.py#L279)), dividido en pasos:

| Paso | Línea |
|---|---|
| PASO 1. Cargar 182 fotos de train (estudiar) y 41 de validation (repasar) | [319](../software/train.py#L319) |
| PASO 2. Preprocesamiento y aumento de datos | [329](../software/train.py#L329) |
| PASO 3. Pesos de clase | [337](../software/train.py#L337) |
| PASO 4. Construir la CNN | [344](../software/train.py#L344) |
| PASO 5. Armar los lotes de imágenes | [372](../software/train.py#L372) |
| **PASO 6. ENTRENAR (`model.fit`)** | [390](../software/train.py#L390) |
| PASO 7. Guardar el mejor modelo | [423](../software/train.py#L423) |
| EarlyStopping y demás controles | [207](../software/train.py#L207) · `build_callbacks` |

Se corre con: `.venv\Scripts\python.exe -m software.train`

## 5. Examen final con las 40 fotos: [software/evaluate.py](../software/evaluate.py)

| ¿Qué busco? | Línea | Qué buscar |
|---|---|---|
| La red responde las fotos de prueba | [147](../software/evaluate.py#L147) | `predict_split` |
| Examen completo | [211](../software/evaluate.py#L211) | `evaluate_run` · `EXAMEN FINAL` |
| Calificación (exactitud, F1, ROC-AUC…) | [80](../software/evaluate.py#L80) | `compute_metrics` |
| Pasar el modelo a la app | [316](../software/evaluate.py#L316) | `promote_model` |

Se corre con: `.venv\Scripts\python.exe -m software.evaluate --split test`

## 6. Inspección en vivo (la app)

| ¿Qué busco? | Archivo y línea | Qué buscar |
|---|---|---|
| Captura de la cámara en el navegador | [frontend/src/hooks/useCamera.ts:126](../frontend/src/hooks/useCamera.ts#L126) | `captureFrame` |
| Calibrar el fondo (caja vacía) | [software/presence_detector.py:148](../software/presence_detector.py#L148) | `CALIBRAR EL FONDO` |
| Detectar la tapa (sustracción de fondo) | [software/presence_detector.py:222](../software/presence_detector.py#L222) | `SUSTRACCIÓN DE FONDO` |
| Procesar cada fotograma en el servidor | [backend/services/classifier_service.py:268](../backend/services/classifier_service.py#L268) | `process` |
| Clasificar con la caja de la tapa | [backend/services/classifier_service.py:300](../backend/services/classifier_service.py#L300) | `_classify` |
| Mediana de 3 predicciones | [software/prediction_stabilizer.py:87](../software/prediction_stabilizer.py#L87) | `DECISIÓN FINAL` |
| Cuántas predicciones junta (3) | [backend/config.py:46](../backend/config.py#L46) | `window` |
| Umbral de la app (0.75 para aprobar) | [backend/config.py:22](../backend/config.py#L22) | `DEFECT_THRESHOLD` |
| Convertir el puntaje en BUENA / MALA | [software/predict.py:280](../software/predict.py#L280) | `interpret` |
