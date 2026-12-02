# Arquitectura de la aplicación web móvil (Fase 9)

TapaVision AI se usa desde **Safari en un iPhone**: el celular solo captura y muestra, y **toda la inteligencia artificial se ejecuta en la computadora Windows**, con el mismo modelo Keras y el mismo preprocesamiento de las fases 6–8. No hay servicios externos, bases de datos ni servidores contratados: todo ocurre dentro de la red Wi-Fi local.

```
 iPhone (Safari)                                   PC Windows (misma red Wi-Fi)
┌─────────────────────────────┐   HTTPS (LAN)   ┌──────────────────────────────────────────┐
│ React + TypeScript (Vite)   │ ──────────────▶ │ FastAPI + Uvicorn  (backend/main.py)     │
│  • getUserMedia: cámara     │  JPEG multipart │  • sirve frontend/dist (mismo origen)    │
│    trasera (environment)    │                 │  • /api/health, /api/model-info          │
│  • Canvas → JPEG (≤960 px)  │                 │  • /api/session (+ /calibrate)           │
│  • 1 envío cada ~500 ms,    │ ◀────────────── │  • /api/predict                          │
│    una sola petición activa │   JSON TRUE /   │        │                                 │
│  • resultado grande + ROI   │   FALSE / estado│        ▼                                 │
└─────────────────────────────┘                 │  OpenCV: decodificar + validar           │
                                                │  PresenceDetector (fondo calibrado)       │
                                                │  InspectionManager + PredictionStabilizer │
                                                │  TaparroscaClassifier → CNN Keras (.keras)│
                                                └──────────────────────────────────────────┘
```

## Decisiones

| Tema | Decisión | Motivo |
|---|---|---|
| Dónde corre la CNN | En la PC, con el `.keras` existente | Sin TensorFlow.js ni conversión de modelos; se reutiliza `software/predict.py` tal cual. |
| Origen | FastAPI sirve el frontend compilado y la API en `https://IP:8000` | Un solo certificado, sin CORS ni contenido mixto. |
| HTTPS | CA local propia (`scripts/generate_certs.py`) | Safari solo permite la cámara en contexto seguro; no se modifica el almacén de Windows. |
| Fuente de imágenes | Fotogramas JPEG enviados por el navegador | No se usa `cv2.VideoCapture()` para el celular. |
| Presencia y duplicados | En el backend, por sesión: `PresenceDetector` + `InspectionManager` de la Fase 8 | Misma lógica probada; una tapa = una inspección = un conteo. |
| Frecuencia | ~2 envíos/s, nunca más de una petición en vuelo | Latencia de Wi-Fi; evita colas y respuestas viejas. |
| Parámetros web | `WebInspectionParams` en `backend/config.py` (2 envíos para confirmar presencia/ausencia, ventana de 3 predicciones) | La Fase 8 suponía ≈10 FPS; a 2 envíos/s esos tiempos serían demasiado lentos. **Provisionales**. |
| Sin modelo | Modo de solo presencia; estado `MODEL_UNAVAILABLE` | Nunca se inventa un resultado ni se muestra "mala" por un error. |
| Almacenamiento | Ninguna imagen se guarda; la calibración vive en memoria | Privacidad; las sesiones se borran al detener la cámara o tras 5 min sin actividad. |

## Flujo de una inspección

1. **Iniciar cámara** (acción explícita del usuario) → `getUserMedia({video:{facingMode:{ideal:"environment"}}, audio:false})`, `<video playsinline muted>`.
2. `POST /api/session` crea una sesión independiente para ese celular.
3. **Calibrar fondo**: con el recuadro vacío se envían 5 fotogramas a `POST /api/session/{id}/calibrate`.
4. Bucle: captura en Canvas → `POST /api/predict` con `session_id` y `seq`.
5. El backend recorta la ROI (cuadrado centrado, 60 % del lado menor), detecta presencia y avanza la máquina de estados:
   `ESPERANDO → TAPA DETECTADA → ANALIZANDO (3 predicciones) → BUENA/MALA/REVISIÓN → ESPERANDO RETIRO`.
6. El resultado se mantiene mientras la tapa siga frente a la cámara; se cuenta **una sola vez**. Al retirarla, vuelve a "ESPERANDO TAPARROSCA".

Si la página se oculta (otra app, bloqueo de pantalla) se detienen la cámara y el bucle; al volver el usuario reinicia y recalibra.

## Mapeo de resultados

| Estado API | Pantalla | Valor |
|---|---|---|
| `APPROVED` | ✓ TAPARROSCA BUENA (verde) | TRUE · clase 1 · `buena` |
| `REJECTED` | ✕ TAPARROSCA MALA (rojo) | FALSE · clase 0 · `mala` |
| `REVIEW_REQUIRED` | ? REQUIERE REVISIÓN (amarillo) | sin clase |
| `ANALYZING` / `CAP_DETECTED` | ANALIZANDO (azul) | sin clase |
| `NO_CAP_DETECTED` / `INCOMPLETE` | ESPERANDO TAPARROSCA (neutro) | sin clase |
| `NOT_CALIBRATED` | CALIBRE EL FONDO | sin clase |
| `MODEL_UNAVAILABLE`, `INVALID_IMAGE`, `INFERENCE_ERROR` | mensaje de error específico | `label = null`, `class_id = null`, `approved = false` |

## Reutilización

| Módulo existente | Uso en la Fase 9 |
|---|---|
| `software/predict.py` (`TaparroscaClassifier.predict_array`) | Inferencia con el mismo preprocesamiento del entrenamiento (normaliza una sola vez la capa `Rescaling`). |
| `software/model_loader.py` | Carga única y errores de modelo (no existe, no entrenado, dañado, incompatible). |
| `software/presence_detector.py` | Detección de presencia por sustracción de fondo. |
| `software/inspection_manager.py`, `prediction_stabilizer.py`, `inspection_result.py` | Máquina de estados, estabilización y resultado por inspección. |
| `software/image_processing.py` | ROI de inspección y recortes. |

La ventana OpenCV `scripts/live_inspection.py` se conserva como herramienta de diagnóstico en la PC. La interfaz de escritorio CustomTkinter que se exploró antes de esta especificación quedó en la rama local `wip/interfaz-escritorio-descartada` y no forma parte del proyecto.
