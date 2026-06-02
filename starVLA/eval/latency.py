"""Small latency helper for deployment-facing smoke checks."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


def measure_latency_ms(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> dict[str, float]:
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "latency_ms_mean": sum(samples) / len(samples),
        "latency_ms_min": min(samples),
        "latency_ms_max": max(samples),
    }
