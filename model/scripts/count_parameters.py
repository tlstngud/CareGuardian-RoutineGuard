"""Count parameters for every tier (per Plan §4.2).

--history-path sisa_sac lists HistorySISAReader (official SAC SISA, preset --reader-preset) in place of
HistoryEncoder + QueryRefiner. --device meta counts without allocating memory.
"""
from __future__ import annotations

import argparse

import torch

from src.models.factory import READER_PRESETS, build_model
from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.full_model import SISARoutineGuard  # noqa: F401
from src.models.heads import OutputHeads
from src.models.tiers import HistoryEncoder, HourSlotEncoder, MinuteEncoder, PatchEncoder, QueryRefiner
from src.models.vitalguard import VitalGuard


def count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def fmt(n: int) -> str:
    return f"{n / 1e6:.2f}M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history-path", choices=("v7", "sisa_sac"), default="v7")
    ap.add_argument("--reader-preset", choices=sorted(READER_PRESETS), default="A")
    ap.add_argument("--device", default="cpu", help="'meta' builds without allocating weights")
    args = ap.parse_args()
    with torch.device(args.device):
        _main(args)


def _main(args):
    arch = {"history_path": args.history_path}
    if args.history_path == "sisa_sac":
        arch["reader"] = args.reader_preset
    full = build_model(arch)
    parts = {
        "PatchEncoder (Phone)": PatchEncoder(),
        "MinuteEncoder": MinuteEncoder(),
        "FeatureAdapter": FeatureMinuteAdapter(),
        "HourSlotEncoder": HourSlotEncoder(),
    }
    if hasattr(full, "history_reader"):
        parts[f"HistorySISAReader ({args.reader_preset})"] = full.history_reader
    else:
        parts["HistoryEncoder"] = HistoryEncoder()
        parts["QueryRefiner"] = QueryRefiner()
    parts["VitalGuard"] = VitalGuard()
    parts["OutputHeads"] = full.heads if hasattr(full, "history_reader") else OutputHeads()
    phone_total = 0
    jetson_total = 0
    print(f"{'Component':<28}{'Params':>12}")
    print("-" * 40)
    for name, mod in parts.items():
        n = count(mod)
        print(f"{name:<28}{fmt(n):>12}")
        if name == "PatchEncoder (Phone)":
            phone_total += n
        else:
            jetson_total += n
    print("-" * 40)
    print(f"{'Phone resident':<28}{fmt(phone_total):>12}")
    print(f"{'Jetson resident':<28}{fmt(jetson_total):>12}")
    print(f"{'Full model':<28}{fmt(count(full)):>12}   ({count(full):,} params, history_path={args.history_path})")


if __name__ == "__main__":
    main()
