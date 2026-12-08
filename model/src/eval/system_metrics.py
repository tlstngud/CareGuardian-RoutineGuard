"""System-level metrics (Plan §7.1)."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class LatencyMeter:
    name: str

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.t0
        print(f"[{self.name}] {self.elapsed*1000:.1f} ms")


def daily_missing_rate(mask) -> float:
    import numpy as np
    arr = np.asarray(mask)
    return float(1.0 - arr.mean())
