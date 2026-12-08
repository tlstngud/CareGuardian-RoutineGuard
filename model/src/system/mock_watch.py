"""MockWatch — emits raw IMU + HR like a Galaxy Watch."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass
class MockWatch:
    sample_rate_hz: int = 25
    rng_seed: int = 2026

    def __post_init__(self):
        self.rng = np.random.default_rng(self.rng_seed)

    def stream_minute(self, walking: bool = False) -> dict:
        n = self.sample_rate_hz * 60
        base = self.rng.normal(0.0, 0.05, size=(n, 3))
        if walking:
            t = np.linspace(0, 60, n)
            gait = 0.5 * np.sin(2 * np.pi * 1.6 * t)
            base[:, 0] += gait
            base[:, 1] += gait * 0.5
        hr = float(self.rng.normal(70 if not walking else 105, 4))
        return {
            "acc_25hz_minute": base.astype(np.float32),
            "hr_bpm": hr,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def fall_event_mock(self) -> dict:
        return {"event": "hard_fall", "timestamp": datetime.utcnow().isoformat()}

    def sos_button(self) -> dict:
        return {"event": "sos", "timestamp": datetime.utcnow().isoformat()}
