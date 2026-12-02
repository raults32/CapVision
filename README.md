# Selección de taparroscas con cómputo bioinspirado

## Problema y objetivo
La selección manual de taparroscas requiere inspección repetitiva. Este proyecto busca desarrollar un prototipo que clasifique taparroscas buenas y defectuosas mediante sensores físicos, una red neuronal de tipo perceptrón multicapa (MLP) y un ESP32.

## Arquitectura propuesta
- PC: Python, TensorFlow/Keras y pySerial. Entrenamiento e inferencia con mediciones numéricas del LDR y FC-51. No se utilizará cámara ni visión artificial. Las dos carpetas de imágenes originalmente propuestas podrán conservarse como referencia visual, no como entradas del modelo operativo.
- ESP32: lectura de sensores, detección de presencia, comunicación USB serial y decisión final.
- TRUE/1: tapa aprobada, LED verde. FALSE/0: tapa rechazada, LED rojo. Si faltan datos, hay baja confianza o falla la comunicación, no aprobar y registrar el motivo.
- En una primera etapa, inspección estática y manual; después adquisición automática y mecanismo de separación.

## Inventario disponible
| Cantidad | Componente | Función |
|---|---|---|
| 1 | ESP32 DevKit V1 (30 pines) | Control y adquisición |
| 1 | Cable USB de datos | Programación y comunicación |
| 2 | Protoboards | Montaje |
| 1 | Módulo LDR de 4 pines | Medición de luz transmitida |
| 1 | Módulo IR FC-51 de 3 pines | Presencia; explorar detección de irregularidades |
| 1 | LED blanco 5 mm | Iluminación inferior |
| 1 | LED verde | Aprobación |
| 1 | LED rojo | Rechazo |
| 3 | Resistencias 220 Ω | Limitación de corriente de LEDs |

Pendientes: soporte e iluminación estable, cables jumper si no están disponibles, mecanismo de transporte y expulsión para automatización física. El FC-51 no es un medidor preciso de altura; validar experimentalmente su utilidad. Verificar niveles de salida de módulos antes de conectarlos a GPIO de 3.3 V.

## Datos y modelo
Carpetas iniciales: dataset/buenas/ y dataset/defectuosas/. Etiquetar según criterios de calidad definidos. Separar entrenamiento, validación y prueba por tapa física o lote, evitando fuga de datos. Registrar CSV etiquetados con ID de tapa, LDR analógico, estado digital IR y, si resulta útil, estadísticas temporales de varias muestras. Mantener constantes posición e iluminación. El IR se usa como presencia y solo como característica de calidad si las pruebas demuestran utilidad. Solo se pueden clasificar defectos que produzcan cambios medibles. Comparar la MLP con una regla de umbral simple. Evaluar matriz de confusión, defectuosas aceptadas, buenas rechazadas y latencia. Guardar modelo, etiquetas, preprocesamiento y umbral elegido con validación.

## Comunicación propuesta
USB serial a 115200 baudios, mensajes delimitados por salto de línea (JSON). El ESP32 envía ID y lecturas al PC; el PC responde con el mismo ID, clase y confianza; el ESP32 aplica regla de decisión, enciende el LED correspondiente y devuelve el resultado final. Un timeout o ID incorrecto no permite aprobar. Calibrar umbrales de sensores antes de usarlos en la decisión.

## Estructura prevista
```
firmware/
software/
  collect.py
  train.py
  predict.py
  serial_comm.py
  app.py
dataset/
  buenas/
  defectuosas/
models/
docs/
tests/
README.md
.gitignore
```
Las fotografías de referencia, datos y modelos grandes se mantienen fuera de Git o en almacenamiento apropiado. No publicar imágenes industriales sin autorización.

## Hoja de ruta
- [ ] 1. Definir defectos, criterios de aceptación y preparar entorno.
- [ ] 2. Probar ESP32 y LEDs por separado.
- [ ] 3. Calibrar LDR e IR con tapas reales y registrar mediciones.
- [ ] 4. Preparar dataset etiquetado y división sin fuga de datos.
- [ ] 5. Entrenar MLP y evaluar con conjunto de prueba independiente.
- [ ] 6. Implementar comunicación serial con respuestas simuladas.
- [ ] 7. Integrar inferencia real y decisión final del ESP32.
- [ ] 8. Incorporar adquisición automática de sensores e interfaz de inspección.
- [ ] 9. Evaluar prototipo y registrar errores, latencia y resultados.
- [ ] 10. Diseñar transporte y mecanismo de rechazo, con protecciones y pruebas antes del uso industrial.

## Estado
Inicio: planificación y documentación. No se ha implementado ni validado hardware o software todavía.
Actualizar este README y documentar pruebas al finalizar cada fase.
