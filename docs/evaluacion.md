# Evaluación del modelo

Cómo se mide el desempeño de la CNN, cómo se elige el umbral y por qué el conjunto de prueba se protege.

> **Estado actual:** las herramientas de evaluación están implementadas y probadas con datos sintéticos. **No existe ninguna métrica real** porque el dataset real todavía no tiene imágenes y no se ha entrenado ningún modelo.

## 1. Flujo y comandos

```powershell
python -m software.train                                  # 1. entrenar (train + validation)
python -m software.evaluate --split validation            # 2. diagnóstico en validación
python -m scripts.optimize_threshold                      # 3. elegir y CONGELAR el umbral (validación)
python -m software.evaluate --split test                  # 4. evaluación final, una sola vez
python -m software.evaluate --split test --promote        #    (o promover después de revisarla)
python -m scripts.generate_training_report                # 5. reporte del experimento
```

Por defecto, todos los comandos usan el último experimento completado. Con `--run run_<id>` se elige otro.

## 2. Convención de clases

**buenas = 1 = clase positiva**; malas = 0. La salida de la red es un score `s` y la decisión es `s ≥ umbral → buena (aprobada)`.

| | Predicha mala (0) | Predicha buena (1) |
|---|---|---|
| **Real mala (0)** | **VN**: mala rechazada (correcto) | **FP**: mala APROBADA (error crítico) |
| **Real buena (1)** | **FN**: buena rechazada (desperdicio) | **VP**: buena aprobada (correcto) |

En las matrices del proyecto, las filas son la clase real y las columnas la predicción, en el orden [malas, buenas]. Se generan la matriz en conteos y la normalizada por fila.

## 3. Métricas

Con VP, VN, FP y FN:

| Métrica | Fórmula | Pregunta que responde |
|---|---|---|
| Accuracy | (VP+VN)/(VP+VN+FP+FN) | ¿Qué fracción se clasificó bien? |
| Precision | VP/(VP+FP) | De las tapas aprobadas, ¿cuántas eran buenas? |
| Recall (sensibilidad) | VP/(VP+FN) | De las buenas, ¿cuántas se aprobaron? |
| F1-score | 2·P·R/(P+R) | Equilibrio entre precision y recall. |
| Specificity | VN/(VN+FP) | De las malas, ¿cuántas se rechazaron? |
| Balanced accuracy | (Recall + Specificity)/2 | Exactitud que no se infla con el desbalance. |
| FPR | FP/(FP+VN) | **Tasa de defectuosas aprobadas.** |
| FNR | FN/(FN+VP) | **Tasa de buenas rechazadas.** |
| Tasa de detección de defectuosas | VN/(VN+FP) | Igual a specificity. |
| AUC-ROC | área bajo la curva ROC | Capacidad de ordenar buenas por encima de malas, con cualquier umbral. |
| Average Precision | área de la curva Precision-Recall | Calidad del ranking para la clase positiva. |
| Brier | promedio de (s − y)² | Qué tan cerca están los scores de 0 y 1 reales (calibración). |

**Por qué la accuracy no basta.** Con 90 buenas y 10 malas, un modelo que aprueba todo tiene 90 % de exactitud pero aprueba el 100 % de las defectuosas (FPR = 1). Por eso el reporte destaca siempre la FPR, la FNR y la balanced accuracy.

**Métricas no calculables.** Si falta una clase o ninguna imagen cae en una predicción, el denominador es cero. Esa métrica queda en `null` y el campo `undefined` explica el motivo. Nunca se rellena con un número.

**Métricas por clase.** Se calculan precision, recall, F1 y soporte para `malas (0)` y `buenas (1)` con `classification_report` de scikit-learn.

## 4. Curvas ROC y Precision-Recall

- **ROC:** muestra la tasa de buenas aprobadas (recall) frente a la tasa de malas aprobadas (FPR) al mover el umbral de 1 a 0. La diagonal representa el azar (AUC = 0.5); un modelo perfecto pasa por la esquina (0, 1) con AUC = 1. El AUC es igual si se toma "malas" como positiva usando el score 1 − s.
- **Precision-Recall (buenas positiva):** precision frente a recall de las buenas. La línea base es la proporción de buenas.
- **Precision-Recall (malas positiva):** evalúa la capacidad de **detectar defectos**. Usa etiquetas invertidas (1 − y) y el score de defecto 1 − s. No debe confundirse con la curva anterior: aprobar bien las buenas no es lo mismo que encontrar todas las defectuosas.

## 5. Umbral de clasificación

El umbral inicial es 0.5, pero no tiene por qué ser el mejor. `scripts/optimize_threshold.py` recorre umbrales de 0.01 a 0.99 (paso configurable), **solo con validación**, y calcula para cada uno:
- accuracy, precision, recall, F1 y specificity;
- defectuosas aprobadas y buenas rechazadas.

Criterio por defecto (`max_fpr`): entre los umbrales cuya tasa de defectuosas aprobadas sea ≤ `MAX_DEFECT_APPROVAL_RATE` (5 %, valor provisional decidido por el proyecto), se elige el que **rechaza menos buenas**.
- Si ningún umbral lo logra, se elige el de menor FPR y se advierte.
- Si para lograrlo se aprueban menos del 50 % de las buenas (`MIN_GOOD_RECALL`), también se advierte, porque el modelo no separa bien las clases.

Alternativas:
- `--criterion youden`: máximo de recall + specificity − 1.
- `--criterion f1`: máximo F1.

Ejemplo: si en validación el umbral 0.5 aprueba 4 de 40 malas (FPR = 10 %) y 0.72 aprueba 1 de 40 (2.5 %) rechazando 3 buenas más, el criterio elige 0.72. **No se asume** un valor como 0.9: se elige con datos.

El resultado se guarda en `evaluation/threshold.json` junto con la comparación entre 0.5 y el umbral elegido, y en una gráfica que muestra cómo cambian las tasas con el umbral.

**Calibración.** El score sigmoide no es necesariamente una probabilidad calibrada. Que una tapa tenga s = 0.8 no implica que el 80 % de esas tapas sean buenas. El reporte incluye el puntaje de Brier y una tabla con el score medio frente a la fracción real de buenas por intervalo, para comprobarlo con datos.

## 6. Evaluación final independiente (test)

El conjunto de prueba estima cómo se comportará el modelo con **tapas físicas que nunca vio**. Solo es válido si no influyó en ninguna decisión. Por eso el código impone:

1. `--split test` exige el umbral **congelado** en `threshold.json`; no acepta `--threshold`. Con `--allow-default-threshold` se evalúa con 0.5, y se registra así.
2. Se verifica que los tres manifiestos tengan el mismo hash que al entrenar.
3. La primera evaluación en test queda registrada. Repetirla exige `--force-retest`, y el reporte la marca como **no independiente**.
4. Después de evaluar test, `optimize_threshold` se niega a cambiar el umbral.

Si después de ver test se decide cambiar algo (arquitectura, umbral, datos), hace falta **un nuevo conjunto de prueba independiente** para volver a estimar la generalización. Los errores en test sirven para documentar limitaciones, no para reajustar el mismo modelo.

## 7. Análisis de errores

Por cada conjunto evaluado se genera `errors_<split>.csv` con estas columnas:
- `image_id`, `cap_id`, `relative_path`;
- `true_label`, `predicted_label`, `model_score`, `decision_threshold`;
- `correct`, `error_type`, `defect_type`;
- señales adicionales: caso dudoso, revisar etiqueta, brillo y enfoque.

El resumen agrupa:
- defectuosas aprobadas y buenas rechazadas;
- casos a menos de 0.10 del umbral;
- tipos de defecto más difíciles (tasa de aprobación por `defect_type`);
- posibles problemas de iluminación o enfoque (umbrales de la Fase 4);
- posibles **etiquetas a revisar**: errores con score muy alejado del umbral.

`gallery_<split>.png` es un mosaico local de errores y casos dudosos con su score. **Nada modifica etiquetas ni imágenes**: los casos señalados requieren revisión humana.

## 8. Generalización y promoción del modelo

La **generalización** es la capacidad de acertar con tapas nuevas. Se estima solo con un conjunto de prueba independiente y separado por taparrosca física. Con pocas tapas en test, la estimación tiene mucha incertidumbre: con 10 malas, un solo error cambia la FPR en 10 puntos.

`--promote` copia el modelo a `models/modelo_taparroscas.keras` y escribe:
- `metadata.json`: experimento, fecha, entrada, preprocesamiento, mapeo, umbral, métricas de validación y prueba, imágenes usadas, estados y limitaciones;
- `class_mapping.json`;
- `evaluation_summary.json`.

Antes de copiar, verifica que el modelo se guarda y recarga con predicciones idénticas. Si ya había un modelo promovido, se guarda en `models/versions/<experimento>/`.

El estado es `aprobado_prototipo` solo si se cumplen los criterios **provisionales** de `config.py`: al menos 20 tapas por clase en test, FPR ≤ 5 % y recall ≥ 80 %. Si no, queda como `experimental`. Ninguno de los dos estados implica aptitud para uso industrial.
