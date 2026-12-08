"""Measure end-to-end latency for one daily batch (Phone route + replay route).

Per-Plan §7.1 target: < 60 s / day on Jetson Orin Nano Super.
"""
from __future__ import annotations

import argparse
import time
from datetime import date

import numpy as np
import torch

from src.data.normalization import FeatureNormalizer, default_methods
from src.inference.edge_pipeline import EdgePipeline
from src.inference.rag import RAGDatabase
from src.models.full_model import SISARoutineGuard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rag", default="/tmp/rag_bench")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()

    rag = RAGDatabase(args.rag, max_rows=2048, enable_slot_tokens=False)
    model = SISARoutineGuard().to(args.device).eval()

    # ★ 5th-pass: default_methods includes log1p_zscore on stds/magnitudes
    # which require non-negative inputs (4th-pass FeatureNormalizer ValueError).
    # Use abs() for benchmark synthetic data, or all-zscore methods for purity.
    rng = np.random.default_rng(0)
    sample = np.abs(rng.standard_normal((4096, 12))).astype(np.float32)
    norm = FeatureNormalizer(methods=default_methods()).fit(sample)
    norm.save("/tmp/norm.pkl")

    pipeline = EdgePipeline(
        model=model,
        rag_db=rag,
        normalizer_path="/tmp/norm.pkl",
        device=args.device,
    )

    minute_features = rng.standard_normal((1440, 12)).astype(np.float32)
    vital_features = rng.standard_normal((1440, 5)).astype(np.float32)
    hr_mask = np.ones(1440, dtype=np.float32)
    wear = np.ones(1440, dtype=np.float32)

    # ★ Warm up the cold-start path: fill 30 days of history under ONE user_id
    # so the measured iters actually exercise the normal-mode forward_slot path.
    # The previous bench used fresh user_id per iter — every iter hit cold-start
    # and the reported latency was unrepresentative of steady-state Jetson load.
    warm_days = 30
    print(f"[benchmark] warming up {warm_days} days of history (cold-start path)...")
    for d in range(warm_days):
        pipeline.process_replay_batch(
            minute_features_raw=minute_features,
            vital_features=vital_features,
            hr_mask=hr_mask, wear_flag=wear,
            user_id="bench_user",
            date=date(2026, 1, 1) + (date(2026, 1, 2) - date(2026, 1, 1)) * d,
        )

    # Now measure steady-state inference (history fully populated).
    elapsed = []
    from datetime import timedelta
    for i in range(args.iters):
        t0 = time.perf_counter()
        pipeline.process_replay_batch(
            minute_features_raw=minute_features,
            vital_features=vital_features,
            hr_mask=hr_mask,
            wear_flag=wear,
            user_id="bench_user",
            date=date(2026, 2, 1) + timedelta(days=i),
        )
        elapsed.append(time.perf_counter() - t0)
    mean = float(np.mean(elapsed))
    print(f"[benchmark] steady-state replay_batch mean={mean*1000:.0f}ms  "
          f"per-iter={[f'{e*1000:.0f}' for e in elapsed]}")
    print("target: < 60 s/day  (Plan §7.1)")


if __name__ == "__main__":
    main()
