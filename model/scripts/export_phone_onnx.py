"""Export PatchEncoder to ONNX for the Phone runtime."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.models.tiers.patch_encoder import PatchEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--patch-ckpt", default="ckpt/stage1_patch.pt")
    p.add_argument("--out", default="ckpt/patch_encoder.onnx")
    args = p.parse_args()
    encoder = PatchEncoder().eval()
    if Path(args.patch_ckpt).exists():
        encoder.load_state_dict(torch.load(args.patch_ckpt, map_location="cpu")["model"], strict=False)
        print(f"[export_phone_onnx] loaded weights from {args.patch_ckpt}")
    else:
        # ★ Explicit warning — exporting random weights is a deployment trap.
        print(f"[export_phone_onnx] WARN: {args.patch_ckpt} not found — exporting UNTRAINED weights.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    encoder.export_onnx(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
