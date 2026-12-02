# Clasificación en tiempo real (Fase 8)

Este documento explica cómo el sistema pasa de clasificar **una foto** (Fase 7)
a inspeccionar **taparroscas que pasan una por una frente a la cámara**, usando
solo la cámara y la computadora: sin sensores, sin microcontroladores, sin
comunicación serial y sin servicios externos.

## 1. Por qué no basta con clasificar cada fotograma

La CNN binaria de la Fase 7 responde a la pregunta *"¿esta imagen se parece a
una tapa buena o a una mala?"*. No responde *"¿hay una tapa?"*. Si se clasificara
cada fotograma:

- una ROI **vacía** también recibiría un score y podría contarse como defecto;
- una tapa que permanece 3 s frente a la cámara a 30 FPS se contaría ~90 veces;
- la mano que coloca la tapa, el desenfoque por movimiento o un reflejo
  producirían decisiones aleatorias.

Por eso la Fase 8 separa tres preguntas, cada una con su módulo:

| Pregunta | Módulo | Técnica |
|---|---|---|
| ¿Hay algo en la ROI y está quieto? | `presence_detector.py` | Sustracción de fondo con OpenCV |
| ¿Cuándo empieza y termina la inspección de una tapa? | `inspection_manager.py` | Máquina de estados con histéresis |
| ¿Qué decide el sistema con varias predicciones? | `prediction_stabilizer.py` | Ventana de scores + agregación |

## 2. Arquitectura

```text
cámara / video ─► RealtimeInspector.step()
                    │
                    ├─ ROI (misma que en la recolección: compute_inspection_roi)
                    ├─ PresenceDetector.detect(roi) ─► PresenceResult (ROI_VACIA, TAPA_PRESENTE, …)
                    ├─ InspectionManager.update(presence, roi, t)
                    │     └─ solo en CLASSIFYING: TaparroscaClassifier.predict_array(roi)  (Fase 7)
                    │           └─ PredictionStabilizer.add(score) ─► decide(umbral)
                    ├─ InspectionResult (una por tapa) ─► SessionManager (CSV + JSONL)
                    └─ PerformanceMonitor (FPS, latencias, inspecciones/minuto)
scripts/live_inspection.py: ventana OpenCV provisional, teclas y resumen
```

El procesamiento es **secuencial** (un solo hilo). La inferencia tarda ≈6 ms en
CPU y solo se ejecuta durante el estado `CLASSIFYING`, con un intervalo mínimo
de 50 ms. Mientras no hay tapa, cada fotograma solo pasa por el detector de
presencia (≈2–5 ms). No se añadieron hilos porque no hacían falta y complican el
cierre seguro de la cámara.

El modelo se carga **una sola vez** al iniciar (`RealtimeInspector.start`). Si no
existe o no está entrenado, el sistema **no arranca** el modo de clasificación y
lo dice explícitamente; para probar cámara, presencia y conteo sin modelo existe
`--presence-only`.

## 3. Detector de presencia (sin sensores)

### 3.1 Calibración del fondo

Con la ROI **vacía y quieta**, la tecla **F** (o `--calibrate`) toma 15
fotogramas y guarda su **mediana** como fondo (`sessions/calibration/background.png`
y `calibration.json`, que incluye la ROI y la resolución). La calibración se
rechaza si:

- hay menos fotogramas de los necesarios;
- la escena cambió durante la calibración (ruido medio > 12 niveles de gris):
  alguien movió la tapa, la mano o la cámara;
- hay una inspección en curso.

Al volver a abrir el programa se reutiliza la calibración guardada **solo si**
coincide la ROI y la resolución. Si no, el sistema avisa `Fondo sin calibrar` y
no inspecciona nada.

### 3.2 Detección en cada fotograma

1. La ROI se reduce a 200×200 px y se pasa a gris con un desenfoque gaussiano.
2. **Compensación de brillo:** se compara la mediana del **anillo exterior** de la
   ROI (8 % del borde, donde normalmente no hay tapa) con la del fondo. Un cambio
   moderado de iluminación (p. ej. +35 %) se corrige y no "inventa" una tapa.
3. Diferencia absoluta con el fondo → umbral (30) → apertura y cierre morfológicos.
4. Contornos externos y su área relativa a la ROI.

| Estado | Condición (valores provisionales en `config.py`) |
|---|---|
| `ROI_VACIA` | ningún objeto ≥ 1 % de la ROI |
| `POSIBLE_TAPA` | objeto entre 1 % y 4 %, o que toca el borde de la ROI (entrando o saliendo) |
| `TAPA_PRESENTE` | un solo objeto ≥ 4 % y ≤ 75 %, sin tocar el borde |
| `MULTIPLES_OBJETOS` | dos o más objetos ≥ 4 % |
| `PRESENCIA_AMBIGUA` | cambio global > 60 % de la ROI (luz brusca, cámara movida) u objeto > 75 % |
| `SIN_CALIBRAR` | no hay fondo |

No se exige que la tapa sea circular: una tapa deformada sigue siendo una tapa y
debe llegar a la CNN para ser rechazada. **La ausencia de tapa nunca se clasifica
como defecto**: simplemente no genera inspección.

## 4. Máquina de estados

```text
            presencia ≥ 5 fotogramas y ≥ 150 ms
WAITING_FOR_CAP ─────────────────────────────► CAP_DETECTED ─► STABILIZING
      ▲                                                            │ quieta ≥ 300 ms
      │                                                            ▼ (desplazamiento ≤ 5 %)
      │  ausencia ≥ 5 fotogramas y ≥ 300 ms                   CLASSIFYING  (≤ 1 inferencia / 50 ms)
WAITING_FOR_REMOVAL ◄──── APPROVED / REJECTED / REVIEW_REQUIRED ◄─┘ ventana llena (5)
      ▲
      └──── INCOMPLETE (se retiró antes de terminar), ERROR (inferencia)
PAUSED (tecla Espacio)        ERROR permanente: modelo no disponible o cámara desconectada
```

- **Histéresis por fotogramas y por milisegundos:** se exigen ambas cosas. A
  200 FPS, 5 fotogramas son 25 ms y no bastan; a 10 FPS, 5 fotogramas son 500 ms.
  Así el comportamiento no depende de la velocidad de la cámara.
- **Movimiento:** si el centroide se desplaza más del 5 % de la ROI entre
  fotogramas, se reinicia la estabilización y se descartan los scores ya
  tomados (pertenecían a una imagen movida).
- **Tiempo máximo:** si en 4 s no se reúnen las predicciones (p. ej. hay dos
  objetos), la inspección termina como `REVIEW_REQUIRED` ("tiempo excedido").
- **Imágenes inválidas:** 10 fotogramas inválidos seguidos → `REVIEW_REQUIRED`.
- **Recalibrar** solo se permite fuera de una inspección. Tras calibrar, el
  sistema exige ver la ROI vacía durante 300 ms antes de aceptar la siguiente tapa.

### 4.1 Una sola inspección por tapa

Cada ciclo de presencia recibe un identificador `INS-000001`, `INS-000002`… Al
emitir el resultado, el sistema pasa a `WAITING_FOR_REMOVAL` y **no vuelve a
inspeccionar** hasta ver la ROI vacía de forma estable. Una tapa quieta durante
minutos produce una sola inspección. Un hueco de 2 fotogramas (parpadeo,
oclusión breve) no cuenta como retirada. `SessionManager.record` es además
idempotente: el mismo identificador no se registra dos veces.

## 5. Estabilización de predicciones

Para cada tapa se toman `PREDICTION_WINDOW = 5` scores (de fotogramas distintos,
separados ≥ 50 ms). La decisión:

| Estrategia | Score agregado | Uso |
|---|---|---|
| `median` (por defecto) | mediana | robusta ante un fotograma aislado |
| `mean` | media | más sensible a valores extremos |
| `vote` | mayoría de `score ≥ umbral` | |
| `consecutive` | todas del mismo lado del umbral | la más conservadora |

Reglas de seguridad (cualquier estrategia):

- dispersión `max − min > 0.30` → `REVIEW_REQUIRED`;
- menos del 80 % de las predicciones del mismo lado que la decisión → `REVIEW_REQUIRED`;
- `approved = score_agregado ≥ umbral`, con el **mismo umbral** del modelo
  promovido (Fase 6). Nunca se usa un umbral distinto en tiempo real.

Una predicción favorable aislada (`0.2, 0.2, 0.95, 0.2, 0.2`) no aprueba una tapa.
Las predicciones de una inspección no pueden añadirse a otra
(`StabilizerError`).

## 6. Resultados y estados

| Estado | Significado | ¿Aprobada? | ¿Cuenta como defecto? |
|---|---|---|---|
| `APPROVED` | decisión válida, buena (TRUE / 1) | sí | no |
| `REJECTED` | decisión válida, el modelo la considera defectuosa (FALSE / 0) | no | sí (según el modelo) |
| `REVIEW_REQUIRED` | hay tapa, pero los datos no permiten decidir | no | **no** |
| `INCOMPLETE` | se retiró o se pausó antes de terminar | no | **no** |
| `ERROR` | fallo operativo | no | **no** |

## 7. Sesiones

`sessions/session_AAAAMMDD_HHMMSS/` (nunca se sobrescribe; si existe se añade `_2`):

- `session_config.json`: modelo, umbral, fuente, ROI, parámetros de presencia y estabilización.
- `inspections.csv` / `inspections.jsonl`: una fila por inspección (22 campos).
- `summary.json`: contadores, porcentajes **sobre decisiones válidas**, latencias,
  inspecciones por minuto, errores del sistema y rendimiento. Los porcentajes
  **no son exactitud**: se desconocen las etiquetas reales de las tapas.
- `evidence/`: solo las imágenes pedidas con la tecla **C**.

La carpeta `sessions/` está excluida de Git.

## 8. Rendimiento

`PerformanceMonitor` distingue FPS de captura, FPS de visualización, inferencias
por segundo e **inspecciones por minuto**, que no equivalen a los FPS: una tapa
ocupa decenas de fotogramas. También registra la media, la mediana y el p95 del
tiempo del detector, del preprocesamiento, de la inferencia, del fotograma
completo y de la inspección.

El ritmo máximo teórico con los parámetros actuales: ≈150 ms para confirmar la
presencia + 300 ms de estabilización + 5 inferencias × 50 ms + 300 ms de ausencia
≈ 1 s por tapa, más el tiempo que tarde la persona en colocarla y retirarla.
Con una cámara a 10 FPS los mínimos por fotogramas dominan (5 fotogramas = 500 ms).

## 9. Uso

```powershell
# Sin modelo entrenado: solo cámara, presencia y conteo
python -m scripts.live_inspection --camera 0 --presence-only --calibrate

# Con el modelo promovido
python -m scripts.live_inspection --camera 0 --calibrate

# Con un video pregrabado (el tiempo sale de los FPS del video)
python -m scripts.live_inspection --video "C:\Videos\tapas prueba.mp4" --calibrate
```

Opciones: `--model`, `--roi x,y,ancho,alto`, `--window`, `--strategy`,
`--no-session`, `--no-display`, `--max-frames`, `--max-seconds`.

| Tecla | Acción |
|---|---|
| Espacio | pausar / reanudar (una inspección en curso queda `INCOMPLETE`) |
| F | calibrar el fondo (ROI vacía y quieta) |
| R | mostrar / ocultar la ROI |
| C | guardar evidencia del fotograma actual |
| S | exportar `summary.json` |
| Q / Esc | salir (cierra la sesión y libera la cámara) |

## 10. Limitaciones

- Todos los umbrales (área, diferencia, tiempos, dispersión) son **provisionales**:
  deben ajustarse con el montaje físico real.
- La sustracción de fondo supone **cámara fija, fondo uniforme e iluminación
  estable**. Una sombra grande o un cambio brusco de luz produce
  `PRESENCIA_AMBIGUA` y obliga a recalibrar.
- Una tapa del **mismo color que el fondo** puede no detectarse. Se recomienda un
  fondo que contraste con todas las tapas.
- Las tapas deben pasar **de una en una**, con la ROI vacía entre ellas.
- No hay seguimiento de objetos: dos tapas juntas son `MULTIPLES_OBJETOS`.
- La CNN sigue sin estar entrenada (dataset real vacío); por eso el modo de
  clasificación no puede validarse todavía.
