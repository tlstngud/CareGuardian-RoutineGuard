"""Pre-stage 3: run FeatureAdapter on ArWISE features → minute embedding memmap."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data.normalization import FeatureNormalizer
from src.models.feature_adapter import FeatureMinuteAdapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-ckpt", default="ckpt/stage2_adapter.pt")
    p.add_argument("--features-raw", default="data/cache/arwise/arwise_features_raw.parquet")
    # ★ Canonical normalizer = Stage 2's ckpt/normalizer.pkl. The legacy
    # arwise_normalizer.pkl is kept as a fallback for environments that
    # ran precompute_arwise_features.py before Stage 2.
    p.add_argument("--normalizer", default="ckpt/normalizer.pkl")
    p.add_argument("--out", default="data/cache/arwise/minute_embeddings.memmap")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=8192)
    args = p.parse_args()

    import pandas as pd
    df = pd.read_parquet(args.features_raw)
    from src.data.feature_schema import FEATURE_NAMES
    raw = df[FEATURE_NAMES].to_numpy(dtype=np.float32)

    norm = FeatureNormalizer.load(args.normalizer)
    norm_arr = norm.transform(raw)

    adapter = FeatureMinuteAdapter().to(args.device).eval()
    if Path(args.adapter_ckpt).exists():
        adapter.load_state_dict(torch.load(args.adapter_ckpt, map_location="cpu")["model"], strict=False)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = norm_arr.shape[0]
    arr = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(N, adapter.out_dim))

    with torch.no_grad():
        for s in range(0, N, args.batch_size):
            x = torch.from_numpy(norm_arr[s : s + args.batch_size]).to(args.device)
            arr[s : s + args.batch_size] = adapter(x).cpu().numpy().astype(np.float16)
    arr.flush()
    print(f"Wrote {N} × {adapter.out_dim} → {out_path}")


if __name__ == "__main__":
    main()
