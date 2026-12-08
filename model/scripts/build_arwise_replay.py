"""Build the ArWISE replay RAG DB and per-scenario today.npz files."""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from src.data.normalization import FeatureNormalizer
from src.inference.rag import RAGDatabase
from src.inference.rag.replay import ArWISEReplayBuilder
from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.tiers.hourslot_encoder import HourSlotEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arwise-root", default="data/arwise/large")
    p.add_argument("--feature-adapter", default="ckpt/stage2_adapter.pt")
    p.add_argument("--hourslot-encoder", default="ckpt/stage3_hourslot.pt")
    p.add_argument("--normalizer", default="ckpt/normalizer.pkl")
    p.add_argument("--output-rag", default="data/rag_db_replay")
    p.add_argument("--scenarios", default="normal,shift,missing,prolonged_inactivity,activity_drop")
    p.add_argument("--n-per-scenario", type=int, default=2)
    p.add_argument("--anchor", default="2026-04-15")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    from src.inference.rag.schema import DEFAULT_MODEL_VERSION
    rag = RAGDatabase(args.output_rag, max_rows=50_000, model_version=DEFAULT_MODEL_VERSION)

    adapter = FeatureMinuteAdapter().to(args.device).eval()
    if Path(args.feature_adapter).exists():
        adapter.load_state_dict(torch.load(args.feature_adapter, map_location="cpu")["model"], strict=False)
    hourslot = HourSlotEncoder().to(args.device).eval()
    if Path(args.hourslot_encoder).exists():
        hourslot.load_state_dict(torch.load(args.hourslot_encoder, map_location="cpu")["model"], strict=False)

    if not Path(args.normalizer).exists():
        # ★ Audit fix: silently falling back to identity normalizer would build
        # the replay DB on UNSCALED features while inference normalizes →
        # distribution shift. Hard-fail like EdgePipeline does.
        raise FileNotFoundError(
            f"normalizer not found: {args.normalizer}. "
            "Train Stage 2 (which writes ckpt/normalizer.pkl) before building the replay DB."
        )
    normalizer = FeatureNormalizer.load(args.normalizer)

    builder = ArWISEReplayBuilder(
        arwise_dataset=None,
        feature_adapter=adapter,
        hourslot_encoder=hourslot,
        normalizer=normalizer,
        rag=rag,
        device=args.device,
    )

    anchor = date.fromisoformat(args.anchor)
    today_dir = Path(args.output_rag) / "today_data"
    today_dir.mkdir(parents=True, exist_ok=True)

    for scenario in args.scenarios.split(","):
        for i in range(args.n_per_scenario):
            arwise_user = f"arwise_user_{i}"
            result = builder.build_user_30day(
                arwise_user_id=arwise_user,
                anchor_date=anchor,
                scenario=scenario,
                scenario_idx=i,
            )
            scenario_id = f"{scenario}_{i:03d}"
            rag.conn.execute(
                "INSERT OR REPLACE INTO replay_scenarios "
                "(scenario_id, scenario_type, user_id, anchor_date, target_slot, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    scenario_id,
                    scenario,
                    result["replay_user_id"],
                    result["anchor_date"].isoformat(),
                    result["target_slot"],
                    json.dumps(result["ground_truth"]),
                ),
            )
            np.savez(
                today_dir / f"{scenario_id}.npz",
                minute_features=result["today_minute_features"],
                minute_mask=result["today_minute_mask"],
                vital_features=result["today_vital_features"],
                hr_mask=result["today_hr_mask"],
                wear_flag=result["today_wear_flag"],
            )
            print(f"  built {scenario_id}: {result['n_inserted_history_slots']} history slots")

    # ★ 6th-pass: close() now also releases memmap FDs (was leaking ~3 per instance).
    rag.close()
    print(f"Built scenarios under {args.output_rag}")


if __name__ == "__main__":
    main()
