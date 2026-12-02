# Cámara y captura de imágenes (Fase 3)

## 1. Cómo funciona OpenCV con la cámara

OpenCV accede a la cámara con `cv2.VideoCapture(indice, backend)`:

- **Índice**: número del dispositivo según Windows (0 = primera cámara, 1 = segunda…). El orden puede cambiar al conectar/desconectar cámaras USB.
- **Backend**: API de Windows que usa OpenCV:
  - `DSHOW` (DirectShow): abre rápido y funciona con casi todas las webcams USB. Es el predeterminado.
  - `MSMF` (Media Foundation): API moderna; a veces tarda varios segundos en abrir.
  - `ANY`: OpenCV elige automáticamente.
- Cada `read()` devuelve `(ok, fotograma)`. El fotograma es un arreglo NumPy `(alto, ancho, 3)` `uint8` en orden **BGR** (no RGB).
- `set(CAP_PROP_FRAME_WIDTH, ...)` y similares son **solicitudes**: la cámara puede ignorarlas. Por eso siempre se consulta la resolución real.

## 2. `CameraManager` (`software/camera.py`)

| Método / atributo | Función |
|---|---|
| `CameraManager(index, width, height, fps, backend, fallback_backends)` | Crea el gestor. **No abre la cámara ni ventanas.** |
| `open()` | Abre la cámara probando el backend principal y luego los alternativos (`MSMF`, `ANY`). Un backend solo se acepta si entrega un fotograma real. |
| `is_open` | Indica si la cámara está abierta. |
| `is_available()` | Comprueba si la cámara puede abrirse (y la vuelve a cerrar). |
| `set_camera_index(i)` | Cambia de dispositivo; si estaba abierta, abre el nuevo. |
| `set_resolution(w, h)` | Solicita otra resolución y devuelve la real. |
| `get_resolution()` | Resolución real `(ancho, alto)`, tomada del último fotograma. |
| `resolution_matches_request()` | `False` si la cámara no aceptó la resolución pedida. |
| `get_fps()` | FPS informados por el controlador o `None`. |
| `read()` | Siguiente fotograma, o `None` si falla una lectura aislada. Tras `CAMERA_MAX_READ_FAILURES` fallos seguidos libera la cámara y lanza `CameraError` (desconexión). |
| `current_frame` | Copia del último fotograma válido. |
| `save_capture(frame, roi)` | Guarda el original y, si se pasa `roi`, su recorte. Devuelve las rutas. |
| `release()` | Libera la cámara (se puede llamar varias veces). |
| `with CameraManager() as c:` | Libera la cámara automáticamente incluso si hay excepciones. |

Funciones auxiliares: `find_available_cameras()`, `build_capture_stem()`, `save_image()`.

Ejemplo:

```python
from software.camera import CameraManager, CameraError
from software.image_processing import compute_centered_roi

try:
    with CameraManager(index=0) as camara:
        camara.open()
        frame = camara.read()
        roi = compute_centered_roi(frame.shape)
        camara.save_capture(frame, roi)
except CameraError as e:
    print(e)
```

## 3. Configuración (`software/config.py`)

| Parámetro | Valor | Significado |
|---|---|---|
| `CAMERA_INDEX` | `0` | Cámara predeterminada |
| `CAMERA_WIDTH` × `CAMERA_HEIGHT` | `1280 × 720` | Resolución solicitada (no garantizada) |
| `CAMERA_FPS` | `30` | FPS solicitados (no garantizados) |
| `CAMERA_BACKEND` | `"DSHOW"` | Backend principal |
| `CAMERA_FALLBACK_BACKENDS` | `("MSMF", "ANY")` | Alternativos en orden |
| `CAMERA_FOURCC` | `"MJPG"` | Códec solicitado; permite 720p a 30 FPS en muchas webcams USB. `None` para desactivarlo |
| `CAMERA_MAX_READ_FAILURES` | `30` | Fallos seguidos antes de declarar desconexión |
| `CAPTURE_FORMAT` | `"jpg"` | Formato de captura |
| `CAPTURE_JPEG_QUALITY` | `95` | Calidad JPG |
| `CAPTURES_DIR` | `captures/` | Carpeta de capturas de prueba |
| `ROI_SIZE_RATIO` | `0.6` | Lado de la ROI como fracción del lado menor (provisional) |
| `ROI_ENABLED_BY_DEFAULT` | `True` | ROI activa al iniciar |

## 4. Programa de prueba (`scripts/test_camera.py`)

Desde la raíz del proyecto con `.venv` activo:

```powershell
python -m scripts.test_camera --list          # buscar cámaras disponibles (0-4)
python -m scripts.test_camera                 # cámara 0
python -m scripts.test_camera --camera 1      # cámara 1
python -m scripts.test_camera --backend MSMF  # forzar Media Foundation
python -m scripts.test_camera --width 640 --height 480 --roi-size 0.5
```

La ventana muestra: nombre del proyecto, estado y backend, índice, resolución real y solicitada, FPS medidos (y los del controlador si los informa), número de capturas, estado de la ROI y los controles. Los textos aparecen sin acentos porque las fuentes integradas de OpenCV no los admiten.

### Controles

| Tecla | Acción |
|---|---|
| `C` | Capturar imagen |
| `R` | Activar / desactivar la región de inspección |
| `Q` o `Esc` | Salir (también al cerrar la ventana con la X) |

## 5. Captura de imágenes

- Se guarda el **fotograma original de la cámara**, nunca la vista con textos o recuadros (estos se dibujan sobre una copia).
- Si la ROI está activa se guarda además su recorte: `captura_20261201_221500.jpg` y `captura_20261201_221500_roi.jpg`.
- Si ya existe un archivo con ese nombre (dos capturas en el mismo segundo) se añade `_01`, `_02`… Nunca se sobrescribe un archivo.
- Tras guardar se comprueba que el archivo exista y no esté vacío; la ventana muestra la confirmación o el error.
- Se usa `cv2.imencode` + escritura con `pathlib` en lugar de `cv2.imwrite`, porque `imwrite` falla en Windows con rutas que contienen acentos o ñ.
- Las capturas van a `captures/`, que está excluida de Git. **No** se guardan en `dataset/buenas` ni `dataset/malas`: el etiquetado corresponde a la Fase 4.

## 6. Región de inspección (ROI)

- Es un **cuadrado centrado** cuyo lado es `ROI_SIZE_RATIO` × el lado menor del fotograma (por ejemplo, 0.6 × 720 = 432 px en 1280×720).
- Es cuadrada porque las taparroscas son circulares y la CNN recibirá imágenes con relación 1:1 (`IMAGE_SIZE = 224×224`), evitando deformarlas al redimensionar.
- Se recalcula con cada fotograma, por lo que se adapta a cualquier resolución, y `clamp_rect` garantiza que nunca salga de la imagen.
- `crop_roi()` devuelve una copia: el fotograma original no se modifica.
- Indica al operador dónde colocar la tapa. No hay detección automática de objetos en esta fase.

## 7. Procesamiento básico (`software/image_processing.py`)

`validate_image`, `compute_centered_roi`, `clamp_rect`, `crop_roi`, `resize_image`, `bgr_to_rgb` y `prepare_for_model` (ROI → 224×224 → RGB, **sin normalizar**). El preprocesamiento definitivo de la CNN se decidirá en la fase de entrenamiento.

## 8. Solución de errores frecuentes

| Mensaje / síntoma | Causa | Solución |
|---|---|---|
| `No se pudo abrir la cámara con índice N` | Cámara desconectada o índice incorrecto | Conéctala y ejecuta `--list` para ver los índices válidos. |
| `abrió pero no entregó imagen` | Otra aplicación usa la cámara | Cierra Zoom, Teams, la app Cámara, OBS o pestañas del navegador que la usen. |
| No abre con ningún backend | Permisos de Windows | Configuración > Privacidad y seguridad > Cámara: activa el acceso a la cámara y *Permitir que las aplicaciones de escritorio accedan a la cámara*. |
| `AVISO: la cámara no admite 1280x720` | Resolución no soportada | Se usa la resolución real; prueba `--width 640 --height 480`. |
| FPS muy bajos con DSHOW | La cámara usa YUY2 sin compresión | Mantén `CAMERA_FOURCC = "MJPG"`, mejora la iluminación (la exposición automática baja los FPS con poca luz) o prueba `--backend MSMF`. |
| `dejó de entregar imágenes` | Desconexión del cable USB o suspensión | Reconecta la cámara y vuelve a ejecutar el programa. |
| `ERROR al guardar` | Carpeta sin permisos, disco lleno o OneDrive bloqueando el archivo | Revisa el mensaje de la terminal; prueba otra carpeta o pausa OneDrive. |
| Imagen negra | Tapa del lente / privacidad física, o cámara IR | Retira la tapa o prueba otro índice. |

## 9. Recomendaciones de captura

**Superficie**
- Fondo **uniforme, mate y sin textura**, de un color que contraste con las tapas (gris medio o negro mate para tapas claras; blanco mate para tapas oscuras).
- Evita superficies brillantes, que generan reflejos que la CNN podría confundir con defectos.

**Iluminación**
- Iluminación **estable y difusa**: tira LED o lámpara con difusor, o una caja de luz sencilla. Evita la luz de ventanas (cambia durante el día).
- Dos fuentes a 45° a ambos lados reducen sombras; una luz anular alrededor de la cámara también funciona.
- Mantén la misma iluminación para todas las capturas del dataset y para la operación.
- Si es posible, desactiva el ajuste automático (exposición/balance de blancos) en el software de la cámara para que las imágenes sean consistentes.

**Posición y distancia**
- Cámara **cenital** (perpendicular a la superficie, mirando hacia abajo) en un soporte fijo; no sostenerla con la mano.
- Distancia típica de 15–30 cm para una webcam; ajústala para que la tapa ocupe aproximadamente el **60–80 % de la ROI** y quede enfocada.
- Coloca una marca física en la superficie que coincida con el centro de la ROI.
- Una sola tapa por inspección, centrada y sin otros objetos dentro de la ROI.

## 10. Limitaciones

- La disponibilidad de 1280×720 a 30 FPS depende de la cámara; los valores reales se muestran en pantalla.
- Los índices de cámara los asigna Windows y pueden cambiar.
- No hay detección automática de la tapa ni control de inspecciones duplicadas (fases posteriores).
- El enfoque, la exposición y el balance de blancos se dejan en automático; OpenCV no los controla de forma fiable en todas las cámaras.
- El programa de prueba es una herramienta de verificación, no la interfaz definitiva.
