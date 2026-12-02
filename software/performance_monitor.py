"""Medición del rendimiento del sistema en tiempo real (Fase 8).

Todo se mide con ``time.perf_counter()`` (o con el reloj que se inyecte, por
ejemplo el tiempo de un video). Distingue:

- FPS de captura: fotogramas recibidos por segundo.
- FPS de visualización: fotogramas mostrados por segundo.
- Inferencias por segundo: llamadas a la red (solo durante CLASSIFYING).
- Taparroscas por minuto: inspecciones terminadas. NO equivale a los FPS:
  una tapa ocupa muchos fotogramas.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Callable

import numpy as np

RATE_WINDOW_S = 2.0     # ventana deslizante para los FPS "actuales"


class PerformanceMonitor:
    """Acumula eventos (para tasas) y duraciones (para estadísticas)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter, max_samples: int = 5000):
        self.clock = clock
        self.started = clock()
        self._events: dict[str, deque] = defaultdict(deque)
        self._counts: dict[str, int] = defaultdict(int)
        self._durations: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_samples))

    def tick(self, event: str, now: float | None = None) -> None:
        """Registra un evento: ``capture``, ``display``, ``inference``, ``inspection``, ``dropped``…"""
        now = self.clock() if now is None else now
        q = self._events[event]
        q.append(now)
        while q and now - q[0] > RATE_WINDOW_S:
            q.popleft()
        self._counts[event] += 1

    def add_duration(self, name: str, ms: float | None) -> None:
        """Registra una duración en ms (``presence``, ``preprocessing``, ``inference``, ``inspection``, ``frame``)."""
        if ms is not None:
            self._durations[name].append(float(ms))

    def rate(self, event: str, now: float | None = None) -> float | None:
        """Eventos por segundo en la ventana reciente (``None`` si no hay datos suficientes)."""
        q = self._events.get(event)
        if not q or len(q) < 2:
            return None
        span = q[-1] - q[0]
        return (len(q) - 1) / span if span > 0 else None

    def count(self, event: str) -> int:
        return self._counts.get(event, 0)

    def stats(self, name: str) -> dict | None:
        values = self._durations.get(name)
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        return {"count": int(arr.size), "mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
                "p95_ms": float(np.percentile(arr, 95)), "min_ms": float(arr.min()), "max_ms": float(arr.max())}

    def summary(self) -> dict:
        elapsed = self.clock() - self.started
        minutes = elapsed / 60 if elapsed > 0 else None
        return {
            "elapsed_s": elapsed,
            "frames_captured": self.count("capture"),
            "frames_displayed": self.count("display"),
            "frames_dropped": self.count("dropped"),
            "inferences": self.count("inference"),
            "inspections": self.count("inspection"),
            "capture_fps_mean": self.count("capture") / elapsed if elapsed > 0 else None,
            "capture_fps_recent": self.rate("capture"),
            "display_fps_recent": self.rate("display"),
            "inferences_per_s_recent": self.rate("inference"),
            "inspections_per_minute": self.count("inspection") / minutes if minutes else None,
            "durations": {name: self.stats(name) for name in sorted(self._durations)},
        }
