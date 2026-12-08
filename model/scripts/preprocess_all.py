"""Run every offline preprocessing step in the right order.

Idempotent: each step skips if its outputs already exist (unless --force).

Pipeline:
  1. verify_data.py    — shape sanity over all dataset wrappers
  2. precompute_arwise_features.py  — raw + normalized parquet + normalizer.pkl
  3. precompute_minute_embeddings.py — FP16 memmap [N, 384] (needs Stage 2 ckpt)
  4. precompute_slot_embeddings.py   — slot + slot_minutes memmap (needs Stage 3 ckpt)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--cache-dir", default="data/cache/arwise")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--scope", default="labeled_only", choices=["labeled_only", "user_subset"])
    p.add_argument("--n", type=int, default=4096, help="features rows (synthetic stand-in)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-arwise", action="store_true")
    p.add_argument("--skip-minute-embed", action="store_true")
    p.add_argument("--skip-slot-embed", action="store_true")
    args = p.parse_args()

    py = sys.executable
    cache = Path(args.cache_dir)
    ckpt = Path(args.ckpt_dir)

    # 1. verify
    if not args.skip_verify:
        run([py, "scripts/verify_data.py", "--data-root", args.data_root])

    # 2. ArWISE features parquet
    arwise_raw = cache / "arwise_features_raw.parquet"
    if args.skip_arwise:
        print("  [skip] ArWISE features (--skip-arwise)")
    elif arwise_raw.exists() and not args.force:
        print(f"  [skip] {arwise_raw} exists (use --force)")
    else:
        # ★ Pass --normalizer so the canonical ckpt/normalizer.pkl is used when present
        # (2nd-audit consolidation fix — must propagate from this orchestrator).
        run([
            py, "scripts/precompute_arwise_features.py",
            "--root", f"{args.data_root}/arwise/large",
            "--out-dir", str(cache),
            "--scope", args.scope,
            "--n", str(args.n),
            "--normalizer", str(ckpt / "normalizer.pkl"),
        ])

    # 3. Minute embeddings memmap (depends on stage2 adapter + normalizer)
    minute_memmap = cache / "minute_embeddings.memmap"
    adapter_ckpt = ckpt / "stage2_adapter.pt"
    if args.skip_minute_embed:
        print("  [skip] minute embeddings (--skip-minute-embed)")
    elif not adapter_ckpt.exists():
        print(f"  [skip] minute embeddings: {adapter_ckpt} missing (run stage 2 first)")
    elif minute_memmap.exists() and not args.force:
        print(f"  [skip] {minute_memmap} exists (use --force)")
    else:
        run([
            py, "scripts/precompute_minute_embeddings.py",
            "--adapter-ckpt", str(adapter_ckpt),
            "--features-raw", str(cache / "arwise_features_raw.parquet"),
            "--normalizer", str(cache / "arwise_normalizer.pkl"),
            "--out", str(minute_memmap),
        ])

    # 4. Slot embeddings memmap (depends on stage3 hourslot)
    slot_memmap = cache / "slot_embeddings.memmap"
    hourslot_ckpt = ckpt / "stage3_hourslot.pt"
    if args.skip_slot_embed:
        print("  [skip] slot embeddings (--skip-slot-embed)")
    elif not hourslot_ckpt.exists():
        print(f"  [skip] slot embeddings: {hourslot_ckpt} missing (run stage 3 first)")
    elif slot_memmap.exists() and not args.force:
        print(f"  [skip] {slot_memmap} exists (use --force)")
    else:
        run([
            py, "scripts/precompute_slot_embeddings.py",
            "--minute-memmap", str(minute_memmap),
            "--n-rows", str(args.n),
            "--hourslot-ckpt", str(hourslot_ckpt),
            "--out-slot", str(slot_memmap),
            "--out-slot-minutes", str(cache / "slot_minutes.memmap"),
        ])

    print("\npreprocess_all.py: done.")


if __name__ == "__main__":
    main()
