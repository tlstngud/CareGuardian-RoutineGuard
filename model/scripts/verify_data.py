"""Walk through all datasets, print shapes/dtypes, fail fast on schema mismatch."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from src.data.datasets import (
    ArWISELargeDataset,
    ArWISEReplayDataset,
    ArWISEV3RawDataset,
    Capture24Dataset,
    MHEALTHDataset,
    PPGDaLiADataset,
    WESADDataset,
)
from src.data.feature_schema import FEATURE_DIM


def check(name: str, expected: tuple, actual: tuple) -> None:
    assert expected == actual, f"{name}: expected {expected}, got {actual}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    args = p.parse_args()

    print("=== CAPTURE-24 (chunk) ===")
    s = Capture24Dataset(args.data_root + "/capture24", mode="chunk", synthetic=True, synthetic_n=4)[0]
    check("raw_chunk", (250, 3), tuple(s["raw_chunk"].shape))

    print("=== CAPTURE-24 (minute) ===")
    s = Capture24Dataset(args.data_root + "/capture24", mode="minute", synthetic=True, synthetic_n=4)[0]
    check("raw_minute", (1500, 3), tuple(s["raw_minute"].shape))
    check("minute_features", (FEATURE_DIM,), tuple(s["minute_features"].shape))

    print("=== ArWISE large ===")
    s = ArWISELargeDataset(args.data_root + "/arwise/large", synthetic=True, synthetic_n=4)[0]
    check("minute_features", (FEATURE_DIM,), tuple(s["minute_features"].shape))

    print("=== ArWISE replay ===")
    s = ArWISEReplayDataset(n_samples=4)[0]
    check("history_minutes", (90, 60, FEATURE_DIM), tuple(s["history_minutes"].shape))
    check("today_minutes", (3, 60, FEATURE_DIM), tuple(s["today_minutes"].shape))

    print("=== ArWISE V3 (acc only) ===")
    s = ArWISEV3RawDataset(args.data_root + "/arwise/v3", synthetic=True, synthetic_n=4)[0]
    assert s["raw_chunks"].dim() == 3

    print("=== PPG-DaLiA / WESAD / MHEALTH ===")
    for cls in (PPGDaLiADataset, WESADDataset, MHEALTHDataset):
        s = cls(n=4)[0]
        check("vital_features", (60, 5), tuple(s["vital_features"].shape))
        check("hrv_features", (60, 1), tuple(s["hrv_features"].shape))

    print("\nverify_data.py: ALL CHECKS PASSED ✓")


if __name__ == "__main__":
    main()
