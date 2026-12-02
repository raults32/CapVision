# Protocolo de prueba manual con taparroscas reales (Fase 8)

Este protocolo sirve para validar la inspección en tiempo real con la cámara y
tapas físicas. Las pruebas automatizadas usan escenas y modelos **simulados**;
solo este protocolo demuestra el comportamiento real. Registre los resultados
**tal como ocurran**, incluidos los fallos.

## 1. Preparación

1. Cámara fija (soporte o trípode), apuntando a una superficie uniforme que
   contraste con las tapas (por ejemplo cartulina mate gris o negra).
2. Iluminación estable, sin luz solar directa ni sombras móviles.
3. Las mismas condiciones que se usaron para el dataset (distancia, ROI, fondo).
4. Tener a mano al menos: 10 tapas buenas, 10 defectuosas **etiquetadas por una
   persona** (anote el `cap_id` o una marca en cada una) y que **no** estén en el
   dataset de entrenamiento.

## 2. Prueba A – Cámara, presencia y conteo (no requiere modelo)

```powershell
python -m scripts.live_inspection --camera 0 --presence-only --calibrate
```

| # | Acción | Resultado esperado | Resultado observado |
|---|---|---|---|
| A1 | ROI vacía 30 s | `ROI_VACIA`, 0 ciclos | |
| A2 | Pulsar F con la ROI vacía | "Fondo calibrado (ruido …)" | |
| A3 | Pulsar F con la mano moviéndose | "Calibración rechazada" | |
| A4 | Colocar una tapa y dejarla 5 s | `TAPA_PRESENTE`, 1 ciclo | |
| A5 | Dejarla 60 s | sigue siendo 1 ciclo | |
| A6 | Retirarla y colocar otra | 2 ciclos | |
| A7 | Pasar la mano rápido por la ROI (< 0,2 s) | sin ciclo nuevo | |
| A8 | Tapa entrando por el borde | `POSIBLE_TAPA` hasta quedar dentro | |
| A9 | Dos tapas a la vez | `MULTIPLES_OBJETOS` | |
| A10 | Encender/apagar una lámpara cercana | `ROI_VACIA` o `PRESENCIA_AMBIGUA`, nunca una tapa | |
| A11 | 20 tapas seguidas, de una en una | 20 ciclos | |
| A12 | Tapa clara, tapa oscura, tapa deformada | las tres detectadas | |
| A13 | Desconectar la cámara (si es USB) | `ERROR CRÍTICO`, cierre seguro | |

Anote también los FPS medios y recientes y el tiempo del detector que imprime
el resumen al salir.

## 3. Prueba B – Clasificación (requiere el modelo promovido)

Solo cuando exista `models/modelo_taparroscas.keras` con `trained: true`.

```powershell
python -m scripts.live_inspection --camera 0 --calibrate
```

1. Pase las tapas **de una en una**, en un orden mezclado que la persona que
   observa la pantalla no conozca de antemano si es posible.
2. Para cada tapa anote: etiqueta humana, estado del sistema, score agregado y
   número de predicciones (el script los imprime por consola y quedan en
   `inspections.csv`).
3. Pulse **C** cuando una decisión parezca incorrecta para guardar evidencia.
4. Al terminar pulse **S** y luego **Q**.

Tabla de resultados (cópiela en una hoja de cálculo):

| Tapa | Etiqueta humana | Estado del sistema | Score | Predicciones | Observaciones |
|---|---|---|---|---|---|

Con esa tabla calcule, **solo sobre las decisiones válidas** (APPROVED /
REJECTED):

- tapas malas aprobadas (falsos positivos) – el error más grave;
- tapas buenas rechazadas;
- cuántas terminaron en `REVIEW_REQUIRED` o `INCOMPLETE` (no son errores de
  clasificación, pero sí afectan al ritmo).

Con 20 tapas los porcentajes tienen mucha incertidumbre: repórtelos como
conteos ("1 de 10 malas aprobada"), no como precisión del sistema.

## 4. Prueba C – Video pregrabado (repetible)

Grabe un video con el montaje (≥ 10 tapas, ROI vacía al principio durante 2 s)
y ejecútelo varias veces:

```powershell
python -m scripts.live_inspection --video "C:\Videos\tapas_prueba.mp4" --calibrate --no-display
```

Los resultados deben ser idénticos en cada ejecución, porque el tiempo sale de
los FPS del video. Sirve para ajustar parámetros sin repetir la prueba física.
No suba los videos a Git (están excluidos en `.gitignore`).

## 5. Criterios para considerar validada la Fase 8

- [ ] Prueba A completa sin falsas detecciones con la ROI vacía.
- [ ] Ningún conteo duplicado en A5, A6 y A11.
- [ ] Prueba B ejecutada con un modelo entrenado y resultados documentados.
- [ ] FPS y latencias reales documentados en el README.

Mientras falte alguno, la Fase 8 se considera **implementada y probada por
simulación, pero no validada físicamente**.
