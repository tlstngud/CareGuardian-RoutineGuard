"""Pre-stage 2: write ArWISE 12-d features (raw + normalized) to parquet."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.datasets import ArWISELargeDataset
from src.data.feature_schema import FEATURE_NAMES
from src.data.normalization import FeatureNormalizer, default_methods


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/arwise/large")
    p.add_argument("--out-dir", default="data/cache/arwise")
    p.add_argument("--scope", default="labeled_only", choices=["labeled_only", "user_subset"])
    p.add_argument("--n", type=int, default=4096)
    # ★ Audit fix: stage 2 trains FeatureAdapter against a normalizer fit on
    # CAPTURE-24 features. If we re-fit one here on ArWISE features, downstream
    # FeatureAdapter receives a different normalization than it was trained
    # against. Prefer the Stage 2 normalizer when it exists.
    p.add_argument(
        "--normalizer",
        default="ckpt/normalizer.pkl",
        help="Existing normalizer to APPLY (preferred — Stage 2 writes this). "
             "If missing, fits a new one and writes to --out-dir/arwise_normalizer.pkl "
             "(scaffolding only — distribution will drift from Stage 2).",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = ArWISELargeDataset(args.root, scope=args.scope, synthetic=True, synthetic_n=args.n)
    rows = []
    feats = []
    for i in range(len(ds)):
        s = ds[i]
        feats.append(s["minute_features"].numpy())
        rows.append({"user_id": s["user_id"], "cohort_label": s["cohort_label"], "timestamp": s["timestamp"]})
    arr = np.stack(feats, axis=0)
    raw_df = pd.DataFrame(arr, columns=FEATURE_NAMES)
    raw_df = pd.concat([raw_df, pd.DataFrame(rows)], axis=1)
    raw_df.to_parquet(out_dir / "arwise_features_raw.parquet", index=False)

    norm_path = Path(args.normalizer)
    if norm_path.exists():
        normalizer = FeatureNormalizer.load(norm_path)
        print(f"[precompute_arwise_features] loaded normalizer from {norm_path}")
    else:
        print(f"[precompute_arwise_features] WARN: {norm_path} missing — fitting on ArWISE "
              "(downstream distribution will differ from Stage 2 expectation).")
        normalizer = FeatureNormalizer(methods=default_methods()).fit(arr)
        normalizer.save(out_dir / "arwise_normalizer.pkl")
    norm_arr = normalizer.transform(arr)
    norm_df = pd.DataFrame(norm_arr, columns=FEATURE_NAMES)
    norm_df = pd.concat([norm_df, pd.DataFrame(rows)], axis=1)
    norm_df.to_parquet(out_dir / "arwise_features_normalized.parquet", index=False)

    idx_df = pd.DataFrame(rows)
    idx_df["row"] = np.arange(len(rows))
    idx_df.to_parquet(out_dir / "arwise_index.parquet", index=False)
    print(f"Wrote {len(rows)} rows to {out_dir}")


if __name__ == "__main__":
    main()
