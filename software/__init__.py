"""Paquete principal del clasificador de taparroscas.

Contiene la configuración centralizada (``config``) y los módulos de cámara,
dataset, red neuronal, entrenamiento, evaluación e inferencia.
"""

import os

# Rendimiento en CPU (Fase 7): en la computadora del proyecto (Intel i5-10210U,
# Windows 11, TensorFlow 2.22) las optimizaciones oneDNN hacen las convoluciones
# ~400 veces más lentas (≈2.5 s frente a ≈6 ms por imagen, medido con
# scripts/benchmark_inference.py). Se desactivan por defecto ANTES de importar
# TensorFlow. Para reactivarlas: definir TF_ENABLE_ONEDNN_OPTS=1 en el entorno.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
