"""Run replay scenarios through the EdgePipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.inference.edge_pipeline import EdgePipeline
from src.inference.rag import RAGDatabase
from src.models.full_model import SISARoutineGuard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full-ckpt", default="ckpt/stage5_full.pt")
    p.add_argument("--vitalguard-ckpt", default="ckpt/stage6_vitalguard.pt")
    p.add_argument("--rag-replay", default="data/rag_db_replay")
    p.add_argument("--normalizer", default="ckpt/normalizer.pkl")
    p.add_argument("--scenarios", default="normal,shift,missing,prolonged_inactivity,activity_drop")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # ★ 6th-pass: with-context cleanup so memmap FDs are released cleanly.
    with RAGDatabase(args.rag_replay) as rag:
        _run(rag, args)


def _run(rag, args):
    model = SISARoutineGuard()
    if Path(args.full_ckpt).exists():
        model.load_state_dict(torch.load(args.full_ckpt, map_location="cpu")["model"], strict=False)
    # ★ Audit fix: Stage 5 doesn't supervise VitalGuard. Merge Stage 6 ckpt here
    # so the demo doesn't run with a randomly-initialized VitalGuard.
    if Path(args.vitalguard_ckpt).exists():
        vg_state = torch.load(args.vitalguard_ckpt, map_location="cpu")["model"]
        model.vitalguard.load_state_dict(vg_state, strict=False)
        print(f"[run_demo] merged VitalGuard from {args.vitalguard_ckpt}")

    pipeline = EdgePipeline(
        model=model,
        rag_db=rag,
        coldstart_config={"min_history_slots": 30, "min_today_minutes": 10},
        normalizer_path=args.normalizer if Path(args.normalizer).exists() else None,
        device=args.device,
    )

    today_dir = Path(args.rag_replay) / "today_data"
    for scenario in args.scenarios.split(","):
        info = rag.query_arwise_replay(scenario)
        if info is None:
            print(f"[skip] {scenario}: no replay record")
            continue
        npz_path = today_dir / f"{info['scenario_id']}.npz"
        if not npz_path.exists():
            print(f"[skip] missing today.npz: {npz_path}")
            continue
        today = np.load(npz_path)
        alerts = pipeline.process_replay_batch(
            minute_features_raw=today["minute_features"],
            vital_features=today["vital_features"],
            hr_mask=today["hr_mask"],
            wear_flag=today["wear_flag"],
            user_id=info["replay_user_id"],
            date=info["anchor_date"],
            minute_mask=today["minute_mask"],
        )
        print(f"\n=== {scenario} ===")
        for a in alerts:
            print(json.dumps({k: v for k, v in a.items() if k not in {"reason_tags", "comparison"}}, default=str))


if __name__ == "__main__":
    main()
