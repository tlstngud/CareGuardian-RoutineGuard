"""BLESimulator — simulates Phone → Jetson BLE/WiFi packet drop & jitter."""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class BLESimulator:
    drop_rate: float = 0.02  # default 2% packet loss
    jitter_ms: int = 30

    def transmit(self, payload: bytes) -> tuple[bool, int]:
        ok = random.random() >= self.drop_rate
        delay_ms = int(random.uniform(0, self.jitter_ms))
        return ok, delay_ms
