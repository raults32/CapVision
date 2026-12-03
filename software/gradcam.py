"""Grad-CAM de diagnóstico para la CNN binaria de taparroscas."""

from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf

from software.dataset_manager import write_bytes_atomic


def save_validation_gradcam(model: keras.Model, images, labels, output: Path, max_images: int = 8) -> Path:
    """Guarda una fila de mapas superpuestos para las clases reales del lote."""
    if max_images < 1 or len(images) == 0 or len(images) != len(labels):
        raise ValueError("Grad-CAM requiere un lote de imágenes con sus etiquetas.")

    batch = tf.convert_to_tensor(images[:max_images], dtype=tf.float32)
    targets = tf.reshape(tf.cast(labels[:max_images], tf.float32), (-1,))
    convolution = next(layer for layer in reversed(model.layers) if isinstance(layer, keras.layers.Conv2D))
    output_layer = model.layers[-1]
    features = keras.Model(model.input, [convolution.output, output_layer.input])
    with tf.GradientTape() as tape:
        maps, dense_input = features(batch, training=False)
        good_logit = tf.reshape(tf.matmul(dense_input, output_layer.kernel) + output_layer.bias, (-1,))
        target_logit = (2 * targets - 1) * good_logit
    gradients = tape.gradient(target_logit, maps)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmaps = tf.nn.relu(tf.reduce_sum(maps * weights, axis=-1))
    heatmaps = tf.math.divide_no_nan(heatmaps, tf.reduce_max(heatmaps, axis=(1, 2), keepdims=True))

    overlays = []
    for image, heatmap in zip(batch.numpy(), heatmaps.numpy()):
        height, width = image.shape[:2]
        alpha = 0.5 * cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
        heat = cv2.applyColorMap(np.rint(alpha[..., 0] * 510).astype(np.uint8), cv2.COLORMAP_JET)
        bgr = image[..., ::-1] * 255
        overlay = (1 - alpha) * bgr + alpha * heat
        overlays.append(np.rint(overlay).astype(np.uint8))
    ok, encoded = cv2.imencode(".png", np.concatenate(overlays, axis=1))
    if not ok:
        raise ValueError("No se pudo codificar la imagen Grad-CAM.")
    output = Path(output)
    write_bytes_atomic(output, encoded.tobytes())
    return output
