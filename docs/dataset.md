# Dataset de taparroscas (Fase 4)

Guía para capturar, importar, etiquetar, validar, dividir y reportar las imágenes que se usarán para entrenar la CNN.

Todos los comandos se ejecutan desde la raíz del proyecto con el entorno virtual activo (`.\.venv\Scripts\Activate.ps1`).

## 1. Estructura y mapeo de clases

```
dataset/
├── buenas/      imágenes originales de tapas aprobadas    -> clase 1 (TRUE)
├── malas/       imágenes originales de tapas defectuosas  -> clase 0 (FALSE)
├── metadata/
│   └── images.csv          registro de todas las imágenes
└── splits/
    ├── train.csv           manifiestos: qué imágenes van a cada conjunto
    ├── validation.csv
    ├── test.csv
    └── split_config.json   semilla, proporciones y distribución real
```

- El mapeo es **explícito** en `software/config.py`: `CLASS_MAPPING = {"buenas": 1, "malas": 0}`. Nunca se deduce del orden alfabético de las carpetas, que daría `buenas = 0`. Una prueba automatizada lo verifica.
- Las carpetas `buenas/` y `malas/` son la **única copia** de las imágenes. Los conjuntos de entrenamiento, validación y prueba son listas CSV, no copias.
- Imágenes, metadatos, divisiones y reportes están excluidos de Git (`.gitignore`). Solo se suben los `.gitkeep`. No publiques fotografías industriales sin autorización.

## 2. Criterios de etiquetado

Antes de capturar, define y escribe tus criterios. Propuesta inicial:

| Clase | Criterio |
|---|---|
| **buenas (1)** | Tapa completa, sin perforaciones, grietas, roturas ni deformaciones; superficie y color dentro de lo normal. |
| **malas (0)** | Cualquier defecto visible que haría rechazar la tapa. |
| **No incluir** | Fotos sin tapa, con varias tapas, con la tapa fuera de la región de inspección, o en las que no puedas decidir. Repítelas en lugar de etiquetarlas al azar. |

Tipo de defecto (`defect_type`, metadato auxiliar; la clasificación sigue siendo binaria):

| Tecla en la captura | Código | Significado |
|---|---|---|
| 1 | `perforacion` | Perforación |
| 2 | `grieta` | Grieta |
| 3 | `deformacion` | Deformación |
| 4 | `rotura` | Rotura |
| 5 | `defecto_superficial` | Defecto superficial (manchas, rayones, rebabas) |
| 6 | `otro` | Otro |
| 7 | `no_aplica` | No aplica (valor automático de las buenas) |
| 8 | `sin_determinar` | Sin determinar (valor inicial de las malas) |

Si dudas de una tapa, sepárala y consúltalo. Una etiqueta incorrecta enseña a la red un error.

## 3. Identificadores: taparrosca física y lote

- **`cap_id`** identifica una tapa física (`tapa_0001`, `tapa_0002`…). Una misma tapa puede tener varias fotos (orientaciones, giros), y todas comparten el `cap_id`.
- **`lot_id`** identifica el lote de origen (`lote_01`…). Úsalo si las tapas vienen de distintas producciones, colores o proveedores.
- Si no se conocen, quedan como `pendiente`.

**¿Por qué importa?** Si fotos de una misma tapa quedan en entrenamiento y en prueba, la red “reconoce la tapa” en lugar de aprender el defecto, y la precisión medida sería falsamente alta (fuga de datos). La división reparte **tapas**, no fotos.

## 4. Capturar con la cámara

```powershell
python -m scripts.collect_dataset --lot lote_01
```

Opciones: `--camera 1`, `--backend MSMF`, `--cap tapa_0040` (continuar una tapa), `--defect grieta` (defecto inicial), `--roi-size 0.5`, `--notes "texto"`.

| Tecla | Acción |
|---|---|
| `B` | Guardar la tapa actual como **buena** (mensaje verde) |
| `M` | Guardar la tapa actual como **mala** (mensaje rojo) |
| `1`–`8` | Tipo de defecto para las siguientes capturas malas |
| `N` | Pasar a una **nueva tapa física** (nuevo `cap_id`) |
| `R` | Activar/desactivar la región de inspección |
| `U` | Deshacer la última captura de la sesión; pulsa `U` otra vez para confirmar |
| `Q` / `Esc` | Salir |

Flujo recomendado por tapa: colócala en la región → (si es mala, elige el defecto con 1–6) → `B` o `M` → gírala y repite 2–4 veces → `N` → siguiente tapa.

Cada captura:
- Se guarda **completa y sin superposiciones** en `dataset/buenas` o `dataset/malas` con un nombre único (`buenas_20261201_221500_3f9a1c.jpg`), en JPG con calidad 95.
- Registra en `images.csv` la etiqueta, la clase, el `cap_id`, el lote, el defecto, la resolución, la fecha, el SHA-256 y las coordenadas de la ROI (`roi = x,y,w,h`). El recorte se hará al entrenar, así que la foto original se conserva.
- Se verifica en disco. Si falla el registro de metadatos, la foto se elimina para no dejar archivos sin registrar.
- Solo se captura al pulsar una tecla. No hay captura continua automática, para evitar cientos de fotos casi idénticas.
- Una tapa no puede tener fotos buenas y malas a la vez; el programa lo impide.

## 5. Importar fotografías existentes

```powershell
python -m scripts.import_dataset --source "C:\Fotos\Buenas" --label buenas --dry-run
```
```powershell
python -m scripts.import_dataset --source "C:\Fotos\Buenas" --label buenas
```
```powershell
python -m scripts.import_dataset --source "C:\Fotos\Malas" --label malas --recursive --lot lote_02
```

- Formatos: JPG, JPEG, PNG, BMP y WEBP (la instalación actual de OpenCV decodifica WEBP).
- Las imágenes se **copian byte a byte** (sin recomprimir). Los originales no se modifican ni se borran.
- Cada archivo se decodifica para verificar que es una imagen real.
- Se omiten los duplicados exactos (SHA-256), tanto los que ya están en el dataset como los repetidos dentro de la carpeta.
- Las subcarpetas solo se incluyen con `--recursive`.
- `--dry-run` muestra qué pasaría sin copiar nada.
- Resumen final: **aceptadas**, **omitidas** (duplicados o extensiones no compatibles) y **rechazadas** (vacías, dañadas o ilegibles).
- Sin `--cap`, las fotos quedan con `cap_id = pendiente`: **no se asume que cada foto sea una tapa distinta**. Usa `--cap` solo si toda la carpeta es de una misma tapa.

## 6. Corregir etiquetas y asignar identificadores

```powershell
python -m scripts.edit_dataset list --pending
```
```powershell
python -m scripts.edit_dataset assign --file "buenas_20261201_2215*" --cap tapa_0050 --lot lote_02
```
```powershell
python -m scripts.edit_dataset relabel --cap tapa_0007 --label malas --defect grieta
```
```powershell
python -m scripts.edit_dataset relabel --image img_3f9a1c2b4d5e --label buenas
```

- `relabel` mueve el archivo a la carpeta correcta, lo renombra con el prefijo de la nueva clase y actualiza `images.csv`. Si algo falla, revierte el movimiento.
- No edites `images.csv` a mano mientras otra herramienta está abierta. Si lo abres en Excel, ciérralo antes de capturar o importar (Windows bloquea el archivo).
- `images.csv` se guarda en UTF-8 con BOM (Excel muestra bien los acentos) y de forma atómica: se escribe un temporal y se reemplaza, así que una interrupción no lo corrompe.

## 7. Validar

```powershell
python -m scripts.validate_dataset
```

Nunca elimina ni modifica imágenes. Genera `reports/dataset/validation.json` y termina con código 1 si hay errores.

| Severidad | Comprobación |
|---|---|
| Error | Imagen corrupta o ilegible · archivo vacío · formato no compatible · metadatos que apuntan a un archivo inexistente · archivo sin metadatos · etiqueta inconsistente (carpeta, clase o `class_id`) · tapa con fotos buenas y malas · misma foto como buena y mala · metadato inválido |
| Advertencia | Duplicado exacto (SHA-256) · casi duplicado entre tapas distintas (dHash) · resolución menor a 224×224 · muy oscura · muy clara · posible desenfoque · nombre fuera de formato · archivo modificado tras registrarse · `cap_id` pendiente · mala sin tipo de defecto |

Umbrales orientativos (en `config.py`, ajustables tras ver fotos reales):

| Indicador | Cálculo | Umbral |
|---|---|---|
| Brillo | Media en escala de grises (0–255) | < 40 oscura, > 215 clara |
| Enfoque | Varianza del Laplaciano (tras reducir a 640 px de ancho) | < 100 posible desenfoque |
| Casi duplicado | dHash de 64 bits, distancia de Hamming | ≤ 4 bits |

El Laplaciano mide la cantidad de bordes nítidos. Una tapa lisa sobre fondo liso puede tener poca varianza aunque esté enfocada, así que revisa visualmente cada advertencia antes de decidir.

## 8. Dividir

```powershell
python -m scripts.split_dataset
```
```powershell
python -m scripts.split_dataset --seed 42 --group-by lot
```

- Proporciones 70/15/15 y semilla 42 (`config.SPLIT_RATIOS`, `config.RANDOM_SEED`). La misma semilla y los mismos metadatos producen siempre la misma división.
- **Por taparrosca** (predeterminado): todas las fotos de un `cap_id` van al mismo conjunto, y se divide cada clase por separado para conservar la proporción buenas/malas.
- **Por lote** (`--group-by lot`): lotes completos (con sus buenas y malas) van al mismo conjunto. Se advierte si un conjunto queda sin alguna clase.
- Los duplicados exactos se mantienen juntos. Si una tapa o una foto idéntica tiene ambas etiquetas, la división se cancela.
- Primero se valida el dataset; si hay errores, no se divide.
- Las imágenes con `cap_id = pendiente` se **excluyen** y se informa cuántas. `--include-pending` las trata como tapas independientes, con una advertencia de posible fuga.
- Se necesitan **al menos 5 tapas físicas por clase** (`SPLIT_MIN_GROUPS_PER_CLASS`); con menos, se informa el problema y no se genera ninguna división. Por debajo de 20 se advierte que las métricas serán poco estables.
- `split_config.json` guarda la distribución **real** obtenida (que no coincide exactamente con 70/15/15 porque se reparten tapas completas), las exclusiones y el SHA-256 de `images.csv`. El reporte avisa si la división quedó desactualizada.
- El conjunto de prueba no se usará para ajustar nada; solo para la evaluación final.

## 9. Reporte

```powershell
python -m scripts.dataset_report
```

Genera en `reports/dataset/`:
- `dataset_report.json`: totales por clase, taparroscas, lotes, porcentajes, duplicados, corruptas, iluminación, enfoque, pendientes de revisión, resoluciones, calidad y distribución por conjunto.
- `01_clases.png`, `02_conjuntos.png`, `03_resoluciones.png` y `04_calidad.png`.

Con el dataset vacío no se generan gráficas y el JSON indica `"dataset_empty": true`.

## 10. Recomendaciones de adquisición

- **Fondo uniforme** y mate, el mismo para buenas y malas.
- **Cámara fija** en soporte cenital a distancia constante. Iluminación estable y difusa, sin luz de ventana (ver `docs/camara.md`, sección 9).
- **Diversidad antes que cantidad**: muchas tapas físicas distintas valen más que muchas fotos de la misma tapa. Usa 2–4 orientaciones por tapa.
- **Todos los tipos de defecto** y distintos grados (leves y evidentes).
- **Condiciones representativas** del uso real: los mismos colores, modelos de tapa e iluminación que habrá en operación.
- **Evita atajos que la red pueda aprender**:
  - No uses un fondo, una hora del día, una iluminación o un color de tapa distinto para cada clase.
  - Si hay tapas de varios colores, captura buenas y malas de **cada** color.
  - No pongas fotos sin tapa en ninguna de las dos clases.
- Revisa el enfoque antes de cada sesión y repite las fotos borrosas.
- **Meta orientativa**: 200–500 imágenes por clase, procedentes del mayor número posible de tapas distintas (por ejemplo, 80–150 tapas por clase con 2–4 fotos cada una). No garantiza ninguna precisión; la calidad y diversidad del dataset y la evaluación determinarán el resultado.
- **Sin aumento artificial de datos** en esta fase. El *data augmentation* se aplicará durante el entrenamiento y solo al conjunto de entrenamiento. No se generan fotografías artificiales para completar el dataset.

## 11. Limitaciones

- Los umbrales de brillo, enfoque y casi duplicados son orientativos y necesitan calibrarse con fotos reales del montaje.
- La búsqueda de casi duplicados compara todos los pares (O(n²)); es rápida para unos miles de imágenes. Para datasets muy grandes, usa `--no-similar`.
- La fecha registrada de las imágenes importadas es la fecha de modificación del archivo original, que puede no coincidir con la fecha real de la foto.
- La validación detecta inconsistencias, pero no puede comprobar que la etiqueta sea correcta; eso depende de la revisión humana.
- Las capturas guardan el fotograma completo y la ROI en metadatos; las imágenes importadas no tienen ROI. La forma de recortar de manera consistente se decidirá en la Fase 5.
