"""End-to-end demo runner: Watch → BLE → Phone → Jetson → caregiver mockup."""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np

from src.inference.edge_pipeline import EdgePipeline
from src.inference.rag import RAGDatabase
from src.models.full_model import SISARoutineGuard
from src.system.caregiver_mockup import render
from src.system.mock_watch import MockWatch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rag", default="/tmp/rag_demo")
    args = p.parse_args()

    rag = RAGDatabase(args.rag, max_rows=4096, enable_slot_tokens=False)
    model = SISARoutineGuard()
    pipeline = EdgePipeline(model=model, rag_db=rag, device="cpu")

    watch = MockWatch()
    # Run pure-replay path for demo (no real ONNX phone runtime required).
    minute_features = np.random.default_rng(0).standard_normal((1440, 12)).astype(np.float32)
    vital = np.random.default_rng(1).standard_normal((1440, 5)).astype(np.float32)
    hr_mask = np.ones(1440, dtype=np.float32)
    wear = np.ones(1440, dtype=np.float32)

    from src.data.normalization import FeatureNormalizer, default_methods
    # ★ 6th-pass: log1p_zscore columns require non-negative inputs (FeatureNormalizer
    # ValueError) — same fix as benchmark_jetson + test fixtures.
    norm = FeatureNormalizer(methods=default_methods()).fit(np.abs(minute_features))
    norm.save("/tmp/_demo_norm.pkl")
    pipeline.normalizer = norm

    alerts = pipeline.process_replay_batch(
        minute_features_raw=minute_features,
        vital_features=vital,
        hr_mask=hr_mask,
        wear_flag=wear,
        user_id="demo_user_001",
        date=date(2026, 4, 22),
    )
    print(f"# generated alerts: {len(alerts)}")
    for a in alerts[:3]:
        print("---")
        print(render(a))


if __name__ == "__main__":
    main()
