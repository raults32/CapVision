"""Pruebas del monitor de rendimiento (Fase 8) con un reloj simulado."""

import pytest

from software.performance_monitor import PerformanceMonitor


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_fps_con_reloj_simulado():
    clock = Clock()
    m = PerformanceMonitor(clock)
    for _ in range(61):
        m.tick("capture")
        clock.t += 1 / 30
    assert m.rate("capture") == pytest.approx(30, rel=0.02)
    assert m.count("capture") == 61


def test_sin_datos_no_inventa_tasas():
    m = PerformanceMonitor(Clock())
    assert m.rate("capture") is None and m.stats("inference") is None
    m.tick("capture")
    assert m.rate("capture") is None                 # un solo evento no define una tasa


def test_ventana_deslizante_refleja_la_velocidad_reciente():
    clock = Clock()
    m = PerformanceMonitor(clock)
    for _ in range(100):                              # 50 FPS
        m.tick("capture")
        clock.t += 0.02
    for _ in range(40):                               # luego 10 FPS durante 4 s
        m.tick("capture")
        clock.t += 0.1
    assert m.rate("capture") == pytest.approx(10, rel=0.05)


def test_estadisticas_de_duracion():
    m = PerformanceMonitor(Clock())
    for v in range(1, 101):
        m.add_duration("inference", v)
    m.add_duration("inference", None)                # se ignora
    s = m.stats("inference")
    assert s["count"] == 100 and s["mean_ms"] == pytest.approx(50.5) and s["median_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05) and (s["min_ms"], s["max_ms"]) == (1, 100)


def test_resumen_distingue_fps_e_inspecciones():
    clock = Clock()
    m = PerformanceMonitor(clock)
    for i in range(600):                              # 20 s a 30 FPS
        m.tick("capture")
        if i % 150 == 0:
            m.tick("inspection")                      # 4 tapas
        clock.t += 1 / 30
    s = m.summary()
    assert s["frames_captured"] == 600 and s["inspections"] == 4
    assert s["capture_fps_mean"] == pytest.approx(30, rel=0.01)
    assert s["inspections_per_minute"] == pytest.approx(12, rel=0.01)
    assert s["frames_dropped"] == 0 and s["durations"] == {}
