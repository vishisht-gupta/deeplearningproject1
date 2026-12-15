# In-process metrics: counters + latency histograms with p50/p95/p99.
#
# Exposed at ``GET /api/metrics``. Histograms keep a sliding window of the
# last N observations per metric – good enough for a single-instance service;
# swap for Prometheus/OpenTelemetry when you run several replicas.

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

import numpy as np


def _key(name: str, labels: dict[str, str]) -> str:
    if not labels:
        return name
    return name + "{" + ",".join(f"{k}={v}" for k, v in sorted(labels.items())) + "}"


class MetricsRegistry:
    def __init__(self, window: int = 2000) -> None:
        self._counters: dict[str, float] = defaultdict(float)
        self._hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._lock = threading.Lock()
        self.started_at = time.time()

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        with self._lock:
            self._counters[_key(name, labels)] += value

    def observe(self, name: str, value: float, **labels: str) -> None:
        with self._lock:
            self._hist[_key(name, labels)].append(float(value))

    @contextmanager
    def timer(self, name: str, **labels: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - start) * 1000, **labels)

    def counter(self, name: str, **labels: str) -> float:
        return self._counters.get(_key(name, labels), 0.0)

    def snapshot(self) -> dict:
        with self._lock:
            hist = {}
            for key, values in self._hist.items():
                arr = np.asarray(values)
                hist[key] = {
                    "count": int(arr.size),
                    "mean": round(float(arr.mean()), 2),
                    "p50": round(float(np.percentile(arr, 50)), 2),
                    "p95": round(float(np.percentile(arr, 95)), 2),
                    "p99": round(float(np.percentile(arr, 99)), 2),
                }
            counters = dict(self._counters)
        cache_hits = counters.get("cache_lookups_total{result=hit}", 0.0)
        cache_total = cache_hits + counters.get("cache_lookups_total{result=miss}", 0.0)
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "counters": counters,
            "histograms_ms": hist,
            "derived": {"cache_hit_rate": round(cache_hits / cache_total, 4) if cache_total else None},
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._hist.clear()


metrics = MetricsRegistry()
