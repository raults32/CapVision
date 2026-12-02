# Pruebas de la aplicación web (Fase 9)

Las pruebas automatizadas usan **modelos sintéticos, escenas dibujadas con OpenCV y un backend simulado**. Verifican la lógica (validación, estados, conteo, seguridad, interfaz), **no la exactitud del clasificador ni el funcionamiento en un iPhone**.

## Automatizadas

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_web_backend.py tests/test_web_certs.py -v
cd frontend; npm test
```

### Resultados reales (2 de diciembre de 2026, Windows 11, Python 3.12.7, Node 24.22.0)

| Conjunto | Resultado |
|---|---|
| `python -m pytest` (todo el proyecto) | **496 aprobadas**, 0 fallidas, 1 de hardware excluida |
| `tests/test_web_backend.py` | 31 aprobadas |
| `tests/test_web_certs.py` | 10 aprobadas |
| `npm test` (Vitest, 6 archivos) | **29 aprobadas** |
| `npm run build` (`tsc --noEmit` + Vite) | correcto; JS 237 kB (75 kB gzip), CSS 5 kB |

Cobertura del frontend: textos y colores de cada estado (BUENA = TRUE, MALA = FALSE; errores nunca como "mala"), indicador de conexión, ROI igual a la del backend, `<video playsinline muted>`, cámara trasera sin audio, tamaño de captura, mensajes de permiso, peticiones multipart a URL relativa, errores HTTP/red/tiempo/cancelación, bucle con **una sola petición activa**, intervalo de 500 ms, descarte de respuestas viejas o tardías, espera creciente ante errores, alternativa de foto, y pantalla completa con backend simulado.

### Ejecución local real (solo PC)

- Backend HTTPS en el puerto 8000 con la CA local: cadena y nombre validados en `localhost` y en la IP de la red; un cliente sin la CA es rechazado. (El `curl` de Windows exige comprobar revocación y la CA local no publica CRL; la verificación se hizo con Python/OpenSSL, sin desactivar ninguna validación.)
- Sin modelo entrenado: `MODEL_UNAVAILABLE` con `label`/`class_id` nulos; archivo de texto → 415.
- Sesión con 1280×720 sintéticos: calibración correcta, 0 falsas detecciones, 0 conteos; ≈11 ms por petición **en la misma PC** (sin Wi-Fi ni CNN).
- Navegador integrado en 375×812 y 812×375: sin desplazamiento horizontal; sin cámara aparece la alternativa de foto. Se detectó y corrigió que el aviso de cámara ocultaba el resultado de la foto.

No hay capturas del iPhone: **no se tuvo acceso al dispositivo**.

## Procedimiento manual en el iPhone (pendiente)

Preparación: [conexion_iphone.md](conexion_iphone.md) completo, `iniciar_web.bat` en ejecución, soporte fijo para el celular, fondo uniforme e iluminación estable.

| # | Prueba | Qué observar / medir | Resultado |
|---|---|---|---|
| 1 | Abrir `https://IP:8000` en Safari | Candado sin advertencias; "Conectado" | |
| 2 | Iniciar cámara | Pide permiso; usa la cámara **trasera**; video fluido, sin pantalla completa forzada | |
| 3 | Denegar el permiso y reintentar | Mensaje "Permiso de cámara denegado" | |
| 4 | Calibrar con el recuadro vacío | "FONDO CALIBRADO"; luego "ESPERANDO TAPARROSCA" estable ≥ 1 min (0 falsas detecciones) | |
| 5 | Colocar una tapa y dejarla 30 s | ANALIZANDO → un resultado; el contador sube **una sola vez** | |
| 6 | Retirar y colocar otra | Vuelve a ESPERANDO; segundo resultado y segundo conteo | |
| 7 | Retirar a media inspección | No se cuenta como buena ni mala | |
| 8 | Girar a horizontal | Pide recalibrar; distribución lado a lado sin desplazamiento horizontal | |
| 9 | Bloquear la pantalla / cambiar de app y volver | Cámara detenida con aviso; se reinicia al pulsar Iniciar | |
| 10 | Apagar el backend con la cámara activa | "Sin conexión con la PC"; al reiniciar se recupera | |
| 11 | Sin modelo entrenado | "SIN MODELO ENTRENADO"; nunca "MALA" | |
| 12 | Foto desde el selector | Resultado de una sola foto | |

Mediciones a registrar (desde el score de la pantalla y la consola del backend):
- **Latencia ida y vuelta** (indicador "Conectado · N ms"): media y máxima en 2 min.
- **Envíos por segundo** efectivos (líneas `POST /api/predict` en la consola por minuto / 60).
- **Tiempo hasta el resultado** desde que se coloca la tapa (cronómetro, 10 tapas).
- `inference_time_ms` y `processing_time_ms` (respuesta JSON o pestaña de red).
- Falsas detecciones con el fondo vacío durante 5 min.
- Con el modelo promovido: tapas buenas y malas etiquetadas por una persona → matriz de confusión real (≥ 20 por clase). Solo estos datos pueden describir la exactitud.

Anote modelo de iPhone, versión de iOS, red Wi-Fi y fecha. No guarde fotos industriales en el repositorio.
