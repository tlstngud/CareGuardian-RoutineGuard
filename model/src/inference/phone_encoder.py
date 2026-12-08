"""Phone-resident PatchEncoder runtime — the ★ GuardSense (Plan §11) Phone app.

Runs on the Android handset: receives raw 25Hz IMU from the Galaxy Watch via BLE,
encodes each 10s patch into a 256-d token via ONNX, computes the 12-d minute feature
in numpy/scipy, and ships `(patch_tokens, minute_features, vital_features)` to the
Jetson over BLE/WiFi (~4.3 MB/day).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.data.feature_extraction import extract_minute_features


class PhonePatchEncoder:
    """Wraps the ONNX session + numpy/scipy minute features."""

    def __init__(self, onnx_path: str | Path):
        self.onnx_path = Path(onnx_path)
        self._session: Any | None = None

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort  # lazy import keeps the package light on dev machines
        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

    def process_minute(self, raw_minute: np.ndarray) -> dict:
        """raw_minute [1500, 3] → {patch_tokens [6, 256], minute_feature [12]}."""
        assert raw_minute.shape == (1500, 3), f"expected [1500,3] got {raw_minute.shape}"
        chunks = raw_minute.reshape(6, 250, 3).astype(np.float32)
        self._ensure_session()
        patch_tokens = self._session.run(None, {"acc": chunks})[0]
        minute_feature = extract_minute_features(raw_minute, normalize=False)
        return {"patch_tokens": patch_tokens, "minute_feature": minute_feature}

    @staticmethod
    def export_onnx(model, output_path: str | Path, opset: int = 17) -> None:
        model.export_onnx(str(output_path), opset=opset)
