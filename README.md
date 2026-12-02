# Selección de taparroscas con cómputo bioinspirado

## Problema y objetivo
Automatizar la inspección visual de taparroscas buenas y defectuosas mediante una cámara conectada a una computadora y una red neuronal convolucional (CNN). Reducir la selección manual y medir la calidad de la clasificación.

## Alcance definitivo
- No utilizar ESP32, LDR, FC-51 ni comunicación serial.
- Cámara conectada directamente a la PC.
- Software local en Python con OpenCV, TensorFlow/Keras y una interfaz de escritorio (Tkinter propuesta).
- Clasificación binaria: TRUE/1 = buena; FALSE/0 = mala o no aprobada. Registrar por separado baja confianza, ausencia de tapa y errores de captura; no contarlos como defectos confirmados.
- El prototipo realiza inspección y clasificación digital; la separación física requiere un mecanismo adicional fuera del alcance inicial.

## Dataset
dataset/buenas/ y dataset/malas/ contienen fotografías etiquetadas. Definir criterios de aceptación y defectos visibles. Capturar distintas tapas físicas, lotes, orientaciones e iluminación representativa. Separar entrenamiento, validación y prueba por tapa física o lote para evitar fuga de datos (70/15/15 como propuesta). No publicar imágenes industriales sin autorización.
Guardar explícitamente el mapa de clases buenas=1, malas=0, el preprocesamiento y el umbral de decisión junto al modelo.

## Arquitectura
Cámara -> OpenCV (captura y preprocesamiento) -> CNN (inferencia) -> decisión binaria -> interfaz y registro.
Usar iluminación estable y soporte fijo. Empezar con una tapa por inspección; evitar clasificar el fondo y contar repetidamente la misma tapa. Evaluar matriz de confusión, defectuosas aprobadas, buenas rechazadas y latencia. Comparar una CNN pequeña con aprendizaje por transferencia si es necesario.

## Estructura prevista
```
software/
  app.py
  train.py
  predict.py
  camera.py
  requirements.txt
dataset/
  buenas/
  malas/
models/
docs/
tests/
.gitignore
README.md
```
Mantener imágenes y modelos grandes fuera de Git o en almacenamiento adecuado.

## Hoja de ruta
- [ ] 1. Configurar Python, entorno virtual y dependencias.
- [ ] 2. Probar cámara y montaje de iluminación.
- [ ] 3. Preparar dataset y criterios de etiquetado.
- [ ] 4. Entrenar CNN y guardar modelo y metadatos.
- [ ] 5. Evaluar con imágenes independientes y ajustar umbral en validación.
- [ ] 6. Implementar inferencia sobre imágenes nuevas.
- [ ] 7. Integrar captura en vivo y evitar inspecciones duplicadas.
- [ ] 8. Crear interfaz de escritorio, indicadores y contadores.
- [ ] 9. Validar prototipo con tapas reales, medir errores y latencia.
- [ ] 10. Documentar instalación, resultados y limitaciones.

## Estado
Planeación y README actualizados. Todavía no se ha implementado ni entrenado el software. La arquitectura reemplaza las propuestas anteriores basadas en ESP32 y sensores. Actualizar documentación y commits al completar cada fase.
