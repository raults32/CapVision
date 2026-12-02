# Entrenamiento de la CNN

Este documento explica cómo se entrena la red del proyecto y los conceptos necesarios para defenderlo académicamente. La arquitectura está descrita en [red_neuronal.md](red_neuronal.md) y la evaluación en [evaluacion.md](evaluacion.md).

> **Estado actual:** el sistema de entrenamiento está implementado y probado técnicamente con datos sintéticos en carpetas temporales. **El entrenamiento real está pendiente** porque el dataset real todavía no tiene imágenes. Ningún número de este documento es un resultado del modelo.

## 1. Cómo ejecutar

```powershell
python -m software.train
python -m software.train --epochs 50 --batch-size 32 --learning-rate 0.001 --name base
python -m software.train --dropout 0.4 --name dropout_04
python -m software.train --no-augmentation --name sin_aumento
tensorboard --logdir experiments
python -m scripts.generate_training_report
python -m scripts.generate_training_report --compare
```

Opciones de `software.train`:

| Opción | Efecto |
|---|---|
| `--epochs`, `--batch-size`, `--learning-rate`, `--dropout` | Sobrescriben los valores de `software/config.py`. |
| `--name` | Se añade al identificador del experimento. |
| `--no-augmentation`, `--no-class-weight` | Desactivan el aumento de datos o los pesos de clase. |
| `--no-tensorboard` | No escribe registros de TensorBoard. |
| `--no-similar` | Omite la búsqueda de casi duplicados (lenta con miles de fotos). |
| `--smoke-test` | Prueba técnica de la Fase 5 con datos sintéticos en memoria. |

El entrenamiento funciona en CPU. TensorFlow no usa GPU en Windows nativo.

## 2. Qué hace `python -m software.train`

1. **Validación previa.** Sin esto, no se entrena:
   - existen `images.csv` y los manifiestos de la Fase 4;
   - el validador del dataset no reporta errores críticos (imágenes corruptas, archivos faltantes, etiquetas contradictorias, duplicados entre clases);
   - `train` y `validation` contienen ambas clases;
   - no hay fuga: ninguna imagen, ruta, grupo ni `cap_id` aparece en dos conjuntos;
   - todas las imágenes de `train` y `validation` se decodifican.

   Las advertencias, como desbalance, pocas tapas por clase o calidad de imagen, se muestran y quedan registradas.
2. **Experimento nuevo** en `experiments/run_<fecha>_<hora>[_nombre]/`. Nunca se sobrescribe uno anterior. Se registran:
   - arquitectura e hiperparámetros;
   - semilla;
   - versiones de las dependencias y dispositivo;
   - imágenes y tapas por clase y conjunto;
   - pesos de clase;
   - hash SHA-256 de los tres manifiestos.
3. **Entrenamiento.** Se entrena con `train` (con aumento de datos) y se monitorea con `validation`. Cada época se muestra así:

   ```
   Época 3/30 | pérdida 0.5806 / val 0.5767 | exactitud 0.71 / val 0.68 | val precision … recall … auc … | lr 1.00e-03 | 0.8 s
   ```
4. **Cierre.** Se generan:
   - `best_model.keras`: mejor época según `val_loss`; se verifica que se carga y predice correctamente;
   - `history.csv` / `history.json`;
   - `metadata.json` de la corrida;
   - 6 curvas de aprendizaje;
   - `diagnosis.json` con el diagnóstico de sobreajuste y subajuste.

**El conjunto `test` nunca se carga durante el entrenamiento.** Solo se lee su manifiesto para verificar que no haya fuga y para registrar su hash. Las pruebas automatizadas lo comprueban.

### Estados de un experimento

| Estado | Significado |
|---|---|
| `creado` / `en_curso` | Preparado o entrenando. |
| `completado` | Terminó sin errores y existe `best_model.keras`. Es el único estado que puede evaluarse. |
| `interrumpido` | Se detuvo con Ctrl+C. Se conservan `checkpoints/` y `history.csv`, pero no se considera terminado. |
| `fallido` | Hubo una excepción o valores NaN/infinitos. Se registra el error. |

### Estructura de un experimento

```text
experiments/run_20261201_230000_base/
├── config.json        ├── metadata.json       ├── checkpoints/checkpoint.keras
├── history.csv        ├── best_model.keras    ├── logs/        (TensorBoard)
├── history.json       ├── diagnosis.json      ├── plots/       (6 curvas)
└── report.md          └── evaluation/         (métricas, umbral, matrices, errores, galería)
```

`experiments/` no se sube a Git. Contiene modelos, rutas de imágenes y galerías del dataset.

## 3. Callbacks

| Callback | Configuración | Función |
|---|---|---|
| EarlyStopping | `val_loss`, paciencia 7, `restore_best_weights=True` | Detiene el entrenamiento si la validación no mejora en 7 épocas y vuelve a los mejores pesos. |
| ModelCheckpoint | `val_loss`, `save_best_only=True` | Guarda el modelo cada vez que mejora la validación. Sobrevive a una interrupción. |
| ReduceLROnPlateau | `val_loss`, factor 0.5, paciencia 3, mínimo 1e-6 | Si la validación se estanca 3 épocas, divide la tasa de aprendizaje entre 2. |
| CSVLogger | `history.csv` | Escribe una fila por época, incluidas la tasa de aprendizaje y la duración. |
| TensorBoard | `logs/` | Permite ver las curvas en vivo con `tensorboard --logdir experiments`. |
| TerminateOnNaN + EpochMonitor | — | Cortan el entrenamiento si la pérdida deja de ser finita y lo marcan como `fallido`. |

Todos los callbacks que toman decisiones usan `val_loss`, nunca métricas de prueba.

## 4. Conceptos

### Aprendizaje supervisado
Cada imagen tiene una etiqueta conocida: `buenas` = 1 y `malas` = 0. El modelo aprende una función `f(imagen) → s ∈ [0, 1]` comparando su salida con la etiqueta y corrigiendo sus pesos. Ejemplo: si una tapa perforada (y = 0) recibe s = 0.8, el error es grande y los pesos se ajustan para bajar ese score.

### Época
Es una pasada completa por todas las imágenes de entrenamiento. Con 300 imágenes de `train` y lotes de 32, una época tiene ⌈300/32⌉ = 10 pasos. `EPOCHS = 30` es un máximo; EarlyStopping puede terminar antes.

### Batch (lote)
Grupo de imágenes que se procesan juntas antes de actualizar los pesos. Con lotes de 32, el gradiente es el promedio de 32 errores. Esto es más estable que usar una sola imagen y más barato que usar todas.

### Tasa de aprendizaje (learning rate, η)
Controla el tamaño de cada corrección. Si es demasiado alta, la pérdida oscila o diverge; si es demasiado baja, el aprendizaje es muy lento. El valor inicial es η = 0.001, y ReduceLROnPlateau la reduce cuando la validación se estanca.

### Descenso de gradiente
La pérdida `L(w)` depende de los pesos. El gradiente `∇L` apunta hacia donde la pérdida crece, así que se avanza en sentido contrario:

```
w ← w − η · ∇L(w)
```

En la práctica se usa una versión estocástica: el gradiente se calcula con cada lote, no con todo el dataset.

### Retropropagación
Calcula `∇L` para los 101 569 parámetros aplicando la regla de la cadena desde la salida hacia la entrada. Para la salida sigmoide con entropía cruzada binaria, el primer término es simplemente `∂L/∂z = s − y`. Ejemplo: para una buena (y = 1) con s = 0.3, la señal de error es −0.7 y empuja los pesos para subir el score.

### Entropía cruzada binaria
```
L = −[ y·log(s) + (1 − y)·log(1 − s) ]
```
Una mala (y = 0) con s = 0.9, es decir, casi aprobada, cuesta −log(0.1) = 2.30. Con s = 0.1 cuesta solo 0.11. La pérdida castiga fuertemente los errores cometidos con seguridad.

**Pesos de clase.** Si hay menos malas que buenas, cada mala pesa más en la pérdida:

```
w_c = n / (2 · n_c)
```

Por ejemplo, con 200 buenas y 100 malas: w_buenas = 0.75 y w_malas = 1.5. Se calculan solo con `train` y se registran en `config.json`.

### Optimizador Adam
Adam mantiene promedios móviles del gradiente (`m`, el momento) y de su cuadrado (`v`), y da a cada peso un paso adaptado:

```
w ← w − η · m̂ / (√v̂ + ε)
```

Es robusto con valores por defecto, por eso es la referencia inicial del proyecto.

### Curvas de aprendizaje
Son las gráficas por época de pérdida, exactitud, precision, recall, AUC y tasa de aprendizaje, para entrenamiento (azul) y validación (naranja), con la mejor época marcada. Se generan solo con valores registrados; si una métrica no existe o tiene NaN, la gráfica se omite y se explica el motivo.

### Sobreajuste
El modelo memoriza las fotos de entrenamiento: la pérdida de entrenamiento baja mientras la de validación sube. Ejemplo: aprende el rayón particular de la tapa 17 en vez del patrón general de una grieta.

El diagnóstico automático lo señala cuando:
- la pérdida de entrenamiento baja y la de validación termina más de 10 % por encima de su mínimo; o
- la exactitud de entrenamiento supera a la de validación por más de 0.15.

### Subajuste
El modelo no aprende ni siquiera el entrenamiento. Se señala con exactitud final menor a 0.70 en ambos conjuntos. Causas posibles:
- defectos invisibles a 128×128;
- etiquetas inconsistentes;
- una tasa de aprendizaje inadecuada.

También se detectan el **estancamiento** (la pérdida de entrenamiento mejora menos de 2 %) y la **inestabilidad** (la pérdida de validación oscila más de 25 % de su media).

Estos umbrales son heurísticos; el diagnóstico orienta, no demuestra nada.

### EarlyStopping
Funciona como regularización por tiempo: al detenerse cuando la validación deja de mejorar, evita seguir memorizando el entrenamiento. Al restaurar los mejores pesos, el modelo final corresponde a la mejor época de validación, no a la última.

## 5. Cómo experimentar sin engañarse

- Cada cambio (dropout, aumento de datos, lr, capacidad, resolución) va en un experimento **independiente** con `--name`, y se compara con `python -m scripts.generate_training_report --compare`.
- Las decisiones se toman con **validación**. El conjunto de prueba se usa una sola vez, al final (ver [evaluacion.md](evaluacion.md)).
- La arquitectura de la Fase 5 es la referencia. Si se modifica, hay que documentar el motivo, la configuración anterior y la nueva, el efecto esperado y el resultado obtenido.
- Recomendaciones según el diagnóstico:
  - **Sobreajuste:** más tapas físicas y lotes; luego más dropout o algo más de aumento de datos.
  - **Subajuste:** revisar las etiquetas; luego más filtros o mayor resolución si los defectos son pequeños.
  - **Inestabilidad:** un conjunto de validación más grande o una tasa de aprendizaje menor.
