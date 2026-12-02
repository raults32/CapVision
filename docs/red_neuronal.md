# Red neuronal convolucional del proyecto

Este documento explica, con fórmulas sencillas y ejemplos del propio proyecto, cómo funciona la CNN que clasifica taparroscas en **buenas (1)** y **malas (0)**. El código está en [`software/model.py`](../software/model.py), el pipeline de datos en [`software/data_pipeline.py`](../software/data_pipeline.py) y el aumento de datos en [`software/augmentation.py`](../software/augmentation.py).

> **Estado (Fase 5):** el modelo está **construido, compilado y probado técnicamente**. **No está entrenado ni validado**: sus salidas actuales son ruido de la inicialización aleatoria y no clasifican tapas. El entrenamiento es la Fase 6.

## Arquitectura del proyecto

| # | Capa | Salida | Parámetros | Función |
|---|---|---|---|---|
| 0 | Entrada | 128×128×3 | 0 | Imagen RGB (0–255) |
| 1 | Rescaling(1/255) | 128×128×3 | 0 | Normaliza a [0, 1] (única vez) |
| 2 | Conv2D 32, 3×3, ReLU | 128×128×32 | 896 | Bordes, contrastes locales |
| 3 | MaxPooling 2×2 | 64×64×32 | 0 | Reduce resolución |
| 4 | Conv2D 64, 3×3, ReLU | 64×64×64 | 18 496 | Combinaciones: curvas, texturas |
| 5 | MaxPooling 2×2 | 32×32×64 | 0 | |
| 6 | Conv2D 128, 3×3, ReLU | 32×32×128 | 73 856 | Patrones complejos: grietas, perforaciones |
| 7 | MaxPooling 2×2 | 16×16×128 | 0 | |
| 8 | GlobalAveragePooling | 128 | 0 | Un valor por filtro |
| 9 | Dense 64, ReLU | 64 | 8 256 | Combina las evidencias |
| 10 | Dropout 0.3 | 64 | 0 | Regularización (solo al entrenar) |
| 11 | Dense 1, Sigmoid | 1 | 65 | P(taparrosca buena) |
| | **Total** | | **101 569** | todos entrenables |

Cálculo de parámetros: en una convolución 3×3, cada filtro tiene `3·3·c_entrada` pesos más 1 sesgo, así que `conv1 = (3·3·3 + 1)·32 = 896`, `conv2 = (3·3·32 + 1)·64 = 18 496`, `conv3 = (3·3·64 + 1)·128 = 73 856`. En una capa densa: `(entradas + 1)·salidas`, así `densa = (128 + 1)·64 = 8 256` y `salida = (64 + 1)·1 = 65`. Lo verifica `python -m scripts.inspect_model`.

---

## 1. Neurona artificial

Una neurona artificial recibe valores `x₁ … xₙ`, multiplica cada uno por un **peso** `wᵢ`, suma un **sesgo** `b` y aplica una **función de activación** `f`:

```
z = w₁·x₁ + w₂·x₂ + … + wₙ·xₙ + b
y = f(z)
```

Ejemplo: la neurona de salida del proyecto recibe las 64 salidas de la capa densa y produce `y = σ(z)`, la probabilidad de que la tapa sea buena.

## 2. Red neuronal convolucional (CNN)

Una CNN es una red diseñada para datos con estructura espacial (imágenes). En lugar de conectar cada píxel con cada neurona, usa **filtros pequeños que se deslizan** por la imagen. Ventajas para las taparroscas:

- **Pocos parámetros:** un filtro 3×3 sirve para toda la imagen (comparte pesos). Una capa densa que conectara 128×128×3 = 49 152 entradas con solo 32 neuronas ya tendría 1,5 millones de pesos.
- **Invarianza aproximada a la posición:** una grieta se detecta igual si está arriba o abajo de la tapa.
- **Jerarquía:** las primeras capas ven bordes; las profundas, formas completas.

## 3. Relación con la visión biológica (y sus límites)

Las CNN se **inspiran** en hallazgos de Hubel y Wiesel sobre la corteza visual primaria (V1) de los mamíferos: neuronas con **campos receptivos locales** que responden a bordes con cierta orientación, organizadas en jerarquías donde capas posteriores integran información de áreas mayores. Esa es la parte "bioinspirada" del proyecto: campos receptivos locales (convolución), detección jerárquica de rasgos y cierta tolerancia a la posición (pooling).

**Una CNN no replica el cerebro.** Diferencias importantes:

- Las neuronas biológicas se comunican con pulsos en el tiempo, tienen dinámica química y miles de conexiones de retroalimentación; la neurona artificial es una suma ponderada seguida de una función.
- El cerebro no aprende con retropropagación de errores tal como se usa aquí.
- La visión humana usa atención, contexto, movimiento de los ojos y conocimiento previo; esta CNN solo ve 128×128 píxeles de una foto fija.
- Una CNN necesita cientos de ejemplos etiquetados; una persona aprende a reconocer una tapa rota con muy pocos.

La analogía es útil para entender la arquitectura, pero no debe interpretarse como un modelo del cerebro.

## 4. Pesos y sesgos

Los **pesos** indican cuánto influye cada entrada; el **sesgo** desplaza el punto en el que la neurona se activa. Son los únicos valores que la red **aprende**. En este proyecto hay 101 569, todos inicializados al azar (con semilla 42 para reproducibilidad) y ajustados durante el entrenamiento. No se usa ningún modelo preentrenado.

## 5. Convolución

Una convolución desliza un filtro `K` de 3×3 sobre la imagen `I` y en cada posición calcula la suma de productos:

```
S(i, j) = Σₘ Σₙ I(i+m, j+n) · K(m, n) + b
```

Con imágenes RGB el filtro tiene profundidad 3 (3×3×3) y suma sobre los tres canales. Con `padding="same"` se rellena el borde para que la salida conserve el tamaño (128×128 → 128×128).

Ejemplo: un filtro como

```
-1  0  +1
-1  0  +1
-1  0  +1
```

responde fuerte en un borde vertical (oscuro a la izquierda, claro a la derecha), como el contorno de una perforación.

## 6. Filtros (mapas de características)

Cada filtro produce un **mapa de características**: una imagen que indica dónde se encontró su patrón. `conv1` tiene 32 filtros, así que produce 32 mapas. Los filtros **no se programan a mano**: el entrenamiento los ajusta para detectar lo que ayude a separar buenas de malas (por ejemplo, bordes irregulares, zonas sin material o cambios bruscos de textura).

## 7. ReLU

```
ReLU(z) = max(0, z)
```

Deja pasar los valores positivos y anula los negativos. Introduce **no linealidad** (sin ella, varias capas equivaldrían a una sola) y es barata de calcular. Su gradiente es 1 para `z > 0`, lo que evita que el aprendizaje se detenga en redes con varias capas.

## 8. MaxPooling

Divide cada mapa en ventanas 2×2 y conserva el **máximo**:

```
| 1  3 |
| 2  8 |  →  8
```

Reduce a la mitad el alto y el ancho (128 → 64 → 32 → 16), disminuye el cómputo y da tolerancia a pequeños desplazamientos: si una grieta se mueve un píxel, el máximo de la ventana casi no cambia. No tiene parámetros.

## 9. GlobalAveragePooling (GAP)

Promedia cada mapa completo en un solo número:

```
gᵏ = (1 / (H·W)) · Σᵢ Σⱼ Fᵏ(i, j)
```

Convierte 16×16×128 en un vector de 128 valores: "cuánto aparece cada patrón en la tapa". Comparado con aplanar (16·16·128 = 32 768 entradas a la capa densa → 2,1 millones de pesos), GAP deja la capa densa en 8 256 parámetros, lo que reduce mucho el sobreajuste con un dataset pequeño. Además hace que el número de parámetros no dependa de la resolución de entrada.

## 10. Capa densa (Dense)

Cada neurona se conecta con todas las entradas: `y = f(W·x + b)`. La capa de 64 neuronas con ReLU **combina** las evidencias de los 128 patrones (por ejemplo, "borde irregular" + "zona oscura dentro de la tapa" → evidencia de perforación).

## 11. Dropout

Durante el entrenamiento apaga al azar el 30 % de las 64 neuronas en cada paso (y escala las restantes por `1/(1−0.3)`). Obliga a la red a no depender de una sola neurona y reduce el sobreajuste. **En inferencia está desactivado**: todas las neuronas participan y la salida es determinista.

## 12. Sigmoide

```
σ(z) = 1 / (1 + e^(−z))
```

Lleva cualquier valor real al intervalo (0, 1). En el proyecto la salida es **P(buena)**:

- `p ≥ 0.5` (umbral provisional) → **1 = buenas**, tapa aprobada.
- `p < 0.5` → **0 = malas**, tapa no aprobada.

El umbral se ajustará en la Fase 6 **solo con el conjunto de validación**. Como aprobar una tapa defectuosa (falso positivo) es el error crítico, probablemente convenga un umbral mayor que 0.5.

## 13. Entropía cruzada binaria (BCE)

Mide qué tan lejos está la probabilidad predicha `p` de la etiqueta real `y ∈ {0, 1}`:

```
L = −[ y · log(p) + (1 − y) · log(1 − p) ]
```

Ejemplos:

| Tapa real | p = P(buena) | Pérdida |
|---|---|---|
| buena (y=1) | 0.95 | 0.05 (bien) |
| buena (y=1) | 0.10 | 2.30 (muy mal) |
| mala (y=0) | 0.90 | 2.30 (muy mal: se aprobaría una defectuosa) |

La pérdida crece mucho cuando la red se equivoca con seguridad, lo que empuja a corregir esos casos. Si el dataset está desbalanceado, el entrenamiento usa **pesos de clase** calculados solo con `train`: `w_c = n / (2·n_c)`.

## 14. Adam

Adam es el algoritmo que actualiza los pesos. Combina el gradiente actual con un promedio de gradientes anteriores (**momento**) y adapta el paso de cada peso según cuánto ha variado su gradiente:

```
m ← β₁·m + (1−β₁)·g          (promedio del gradiente)
v ← β₂·v + (1−β₂)·g²         (promedio del gradiente al cuadrado)
w ← w − η · m̂ / (√v̂ + ε)
```

con tasa de aprendizaje `η = 0.001`. `ReduceLROnPlateau` la reduce a la mitad si la pérdida de validación deja de mejorar.

## 15. Propagación hacia adelante (forward pass)

Es el cálculo de la salida a partir de una imagen:

```
foto → ROI / cuadrado sin deformar → 128×128 RGB → /255
     → conv1 → pool → conv2 → pool → conv3 → pool → GAP → densa → dropout → sigmoide → p
```

La prueba técnica (`python -m software.train --smoke-test`) comprueba que la salida tenga forma `(n, 1)`, sea finita y esté en [0, 1].

## 16. Retropropagación (backpropagation)

Calcula cuánto contribuyó cada peso al error, aplicando la **regla de la cadena** desde la salida hacia la entrada:

```
∂L/∂w = ∂L/∂p · ∂p/∂z · ∂z/∂w
```

Para sigmoide + BCE el primer tramo queda muy simple: `∂L/∂z = p − y`. Con esos gradientes, Adam ajusta los 101 569 parámetros. La prueba técnica verifica que, tras dos pasos de entrenamiento, **los 10 tensores de pesos cambian** y la pérdida es finita.

## 17. Aprendizaje supervisado

Cada imagen de entrenamiento lleva su etiqueta correcta (de la carpeta `buenas/` o `malas/`, con el mapeo explícito de `config.CLASS_MAPPING`). El ciclo es:

1. Forward: la red predice `p`.
2. Se mide el error con BCE.
3. Backpropagation + Adam ajustan los pesos.
4. Se repite con todos los lotes (una **época**) durante varias épocas.

Los tres conjuntos tienen funciones distintas: **train** ajusta pesos; **validation** decide cuándo parar, qué checkpoint guardar y el umbral; **test** se usa **una sola vez** al final para medir el desempeño real. Están separados por taparrosca física, así que la red nunca ve en validación o prueba una tapa que ya vio en entrenamiento.

## 18. Sobreajuste (overfitting)

Ocurre cuando la red **memoriza** las fotos de entrenamiento en vez de aprender qué hace defectuosa a una tapa: la pérdida de entrenamiento baja pero la de validación sube. Es el riesgo principal con pocos cientos de imágenes. Medidas del proyecto:

- Red pequeña (101 569 parámetros) y GAP en lugar de aplanar.
- Dropout 0.3.
- Aumento de datos suave **solo en entrenamiento**: giros de ±14°, desplazamientos de ±5 %, zoom ±10 %, brillo y contraste ±10 %. No se usan espejos (invertirían textos impresos), ni ruido, desenfoque o borrado de zonas, porque podrían ocultar o fabricar defectos.
- `EarlyStopping` con restauración de los mejores pesos según `val_loss`.
- División por taparrosca física para que la validación sea honesta.

## 19. Cómo aprende a distinguir taparroscas buenas y malas

Al inicio los filtros son aleatorios y la red responde ≈0.5 para todo (es lo que muestra hoy la prueba técnica). Durante el entrenamiento:

1. Si una tapa **mala** recibe `p` alta, el gradiente `p − y` es positivo y grande: los pesos que la hicieron parecer buena se reducen.
2. Poco a poco, los filtros de `conv1` se vuelven detectores de bordes y contrastes; los de `conv2` y `conv3` combinan esos bordes en patrones como **contornos rotos, agujeros, grietas o deformaciones del borde circular**.
3. GAP resume cuánto aparece cada patrón; la capa densa aprende qué combinación indica defecto.

Advertencia: la red aprende **cualquier** diferencia consistente entre las carpetas, no necesariamente el defecto. Si todas las malas se fotografían con otra luz, otro fondo u otro color de tapa, la red aprenderá ese **atajo**. Por eso el protocolo del dataset exige el mismo montaje para ambas clases, y por eso las bandas negras de la estrategia `pad` deben ser iguales en ambas clases (misma resolución y orientación de captura). La Fase 6 deberá revisar los errores y, si es posible, visualizar qué regiones usa la red.

---

## Preprocesamiento único

El mismo código (`image_processing.prepare_for_model`) se usa en entrenamiento, validación, prueba e inferencia:

1. Recortar la ROI registrada (cuadrada) si existe.
2. Si la región no es cuadrada, hacerla cuadrada **sin deformar**: `pad` (bandas negras, opción por defecto, no pierde píxeles) o `crop` (cuadrado central). Se configura con `ASPECT_STRATEGY`.
3. Redimensionar a 128×128 con `INTER_AREA`.
4. Convertir BGR (OpenCV) → RGB.
5. Entregar `uint8` 0–255. La división entre 255 la hace **una sola vez** la capa `Rescaling` del modelo; el pipeline nunca normaliza, para que no se normalice dos veces.

## Estados del modelo

| Estado | Significado | Fase 5 |
|---|---|---|
| Construido | Arquitectura creada | ✅ |
| Compilado | Optimizador, pérdida y métricas definidos | ✅ |
| Probado técnicamente | Forward, backward, callbacks y guardado verificados con datos sintéticos | ✅ |
| Entrenado | Pesos ajustados con el dataset real | ❌ Fase 6 |
| Validado | Desempeño medido en validación y prueba | ❌ Fase 6 |

## Métricas (clase positiva = buenas)

| Métrica | Significado en el proyecto |
|---|---|
| TP | buena aprobada |
| TN | mala rechazada |
| **FP** | **mala aprobada: error crítico** |
| FN | buena rechazada: desperdicio |
| Precision = TP/(TP+FP) | de las aprobadas, cuántas eran buenas |
| Recall = TP/(TP+FN) | de las buenas, cuántas se aprobaron |
| AUC | capacidad de separar clases con cualquier umbral |

Ninguna de estas métricas tiene todavía un valor real: se calcularán en la Fase 6.
