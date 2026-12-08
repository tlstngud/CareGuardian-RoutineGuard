"""Pre-stage 4: run HourSlotEncoder over minute embeddings → slot embeds + slot_minutes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.models.tiers.hourslot_encoder import HourSlotEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minute-memmap", default="data/cache/arwise/minute_embeddings.memmap")
    p.add_argument("--n-rows", type=int, required=True)
    p.add_argument("--hourslot-ckpt", default="ckpt/stage3_hourslot.pt")
    p.add_argument("--out-slot", default="data/cache/arwise/slot_embeddings.memmap")
    p.add_argument("--out-slot-minutes", default="data/cache/arwise/slot_minutes.memmap")
    p.add_argument("--save-slot-minutes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    minute_dim = 768
    minute_arr = np.memmap(args.minute_memmap, dtype=np.float16, mode="r", shape=(args.n_rows, minute_dim))
    # Group every 60 minutes → 1 slot
    n_slots = args.n_rows // 60
    minute_grouped = minute_arr[: n_slots * 60].reshape(n_slots, 60, minute_dim)

    model = HourSlotEncoder().to(args.device).eval()
    if Path(args.hourslot_ckpt).exists():
        model.load_state_dict(torch.load(args.hourslot_ckpt, map_location="cpu")["model"], strict=False)

    Path(args.out_slot).parent.mkdir(parents=True, exist_ok=True)
    out_slot = np.memmap(args.out_slot, dtype=np.float16, mode="w+", shape=(n_slots, model.out_dim))
    out_minutes: np.memmap | None = None
    if args.save_slot_minutes:
        out_minutes = np.memmap(
            args.out_slot_minutes, dtype=np.float16, mode="w+", shape=(n_slots, 60, model.out_dim)
        )

    with torch.no_grad():
        bs = 64
        for s in range(0, n_slots, bs):
            chunk = torch.from_numpy(minute_grouped[s : s + bs].astype(np.float32)).to(args.device)
            slot_embed, slot_minutes = model(chunk)
            out_slot[s : s + chunk.size(0)] = slot_embed.cpu().numpy().astype(np.float16)
            if out_minutes is not None:
                out_minutes[s : s + chunk.size(0)] = slot_minutes.cpu().numpy().astype(np.float16)
    out_slot.flush()
    if out_minutes is not None:
        out_minutes.flush()
    print(f"Wrote {n_slots} slots → {args.out_slot}")


if __name__ == "__main__":
    main()
