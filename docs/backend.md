# Backend local FastAPI (Fase 9)

Código en `backend/`: `main.py` (aplicación, arranque y seguridad), `config.py` (parámetros), `schemas.py` (respuestas), `network.py` (IP locales), `routes/health.py`, `routes/prediction.py` y `services/classifier_service.py` (modelo, validación de imágenes y sesiones).

## Arranque

```powershell
iniciar_web.bat                                  # verifica el entorno e inicia en HTTPS
.\.venv\Scripts\python.exe -m backend.main       # lo mismo, sin verificaciones
.\.venv\Scripts\python.exe -m backend.main --http --host 127.0.0.1   # solo pruebas en la propia PC
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000         # desarrollo (HTTP)
```

`iniciar_web.bat` **no instala nada**: comprueba `.venv`, las dependencias, `frontend/dist`, los certificados y la regla de firewall, e indica el comando para corregir cada falta.

El modelo se carga **una vez** en el `lifespan` (en un hilo, para no bloquear). Si no existe, el servidor arranca igual y reintenta cada 30 s cuando llega una petición. La inferencia corre fuera del bucle de eventos (`asyncio.to_thread`) y un semáforo limita las inferencias simultáneas (1 por defecto).

## Endpoints

| Método y ruta | Uso | Respuesta |
|---|---|---|
| `GET /api/health` | Estado del servidor y del modelo | `server`, `model_available`, `model_trained`, `ready`, `model_version`, `message`, `active_sessions`, `https` |
| `GET /api/model-info` | Información pública del modelo, ROI y parámetros | `input_size`, `class_mapping`, `threshold`, `threshold_validated`, `roi`, `inspection`… (sin rutas) |
| `POST /api/session` | Crea una sesión de inspección continua | `session_id`, `ttl_s`, `calibration_frames`, `model_ready` |
| `POST /api/session/{id}/calibrate` | Calibra el fondo (`frames`: 3–10 imágenes) | `calibrated`, `roi`, `frame_size`, `noise` |
| `DELETE /api/session/{id}` | Borra la sesión (fondo, ventana y contadores) | `removed` |
| `POST /api/predict` | Clasifica (`image`; opcional `session_id`, `seq`) | `PredictionResponse` |

Sin `session_id`, `/api/predict` clasifica **una sola fotografía** (alternativa sin cámara): no hay detección de presencia ni estabilización, y la respuesta lo advierte en `warnings`.

Ejemplo de respuesta (valores ilustrativos, no son una medición):

```json
{
  "success": true, "mode": "session", "seq": 42, "status": "APPROVED",
  "message": "TAPARROSCA BUENA", "label": "buena", "class_id": 1, "approved": true,
  "score": 0.93, "threshold": 0.5, "inspection_id": "1a2b3c4d-0003", "prediction_count": 3,
  "window": 3, "inference_time_ms": 41.0, "processing_time_ms": 55.2, "presence": "PRESENT",
  "roi": [144, 424, 432, 432], "frame_size": [720, 1280],
  "counters": {"approved": 3, "rejected": 1, "review": 0, "incomplete": 0, "errors": 0},
  "model_version": "run_...", "warnings": []
}
```

Errores (`success: false`): `INVALID_IMAGE` (415 formato, 413 tamaño, 422 dañada o dimensiones), `SESSION_NOT_FOUND` (404), `SERVER_BUSY` (503), `INVALID_REQUEST` (422), `INTERNAL_ERROR` (500, sin detalles).

## Validación y seguridad

- Tamaño máximo 6 MB por imagen (se leen como máximo 6 MB + 1 byte) y límite global por `Content-Length`.
- Formato real por **firma de bytes**: JPEG, PNG o WebP. HEIC no se acepta (el navegador envía JPEG desde el Canvas).
- Dimensiones entre 64 y 4096 px por lado; decodificación con OpenCV (aplica la orientación EXIF).
- No se guardan imágenes. No se exponen rutas del sistema ni trazas de excepciones al cliente.
- Cabeceras: `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(self)`, `Cache-Control: no-store` en `/api`.
- CORS desactivado (mismo origen). Para desarrollo: `TAPAVISION_CORS_ORIGINS=https://IP:5173` (orígenes explícitos, nunca `*`).
- Sesiones: máximo 20, caducan tras 5 min sin actividad; una tarea las limpia cada 30 s.
- Sin autenticación: el servidor solo debe ser accesible en la red privada (ver [conexion_iphone.md](conexion_iphone.md)).

## Configuración (variables de entorno opcionales)

| Variable | Defecto |
|---|---|
| `TAPAVISION_MODEL_PATH` | `models/modelo_taparroscas.keras` |
| `TAPAVISION_PORT` / `TAPAVISION_HOST` | `8000` / `0.0.0.0` |
| `TAPAVISION_MAX_UPLOAD_BYTES` | 6 MB |
| `TAPAVISION_MAX_CONCURRENT` | 1 |
| `TAPAVISION_SESSION_TTL_S` | 300 |
| `TAPAVISION_CORS_ORIGINS` | vacío |

Los parámetros de inspección web (`WebInspectionParams`) son **provisionales**: se eligieron para ~2 envíos/s y deben ajustarse con el montaje real.
