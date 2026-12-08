"""HAR-70+ OOD AUC: compare v5b / v6 / v7 ckpts.

ID samples: ArWISE replay normal samples (history=ArWISE, today=ArWISE normal).
OOD samples: same history (ArWISE), today=HAR-70+ minute features (cyclically
filled across 1440 timesteps, mask=1 for filled regions, 0 for rest).
"""
import sys
sys.path.insert(0, "/workspace/sisa-routineguard")

import json
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.models.full_model import SISARoutineGuard
from src.training.utils import autocast_bf16, load_checkpoint


HAR70_DIR = Path("/data/har70/har70plus_minutes_npz")


def load_har70_pool():
    feats = []
    for f in sorted(HAR70_DIR.glob("*.npz")):
        arr = np.load(f)["features"]
        feats.append(arr)
    pool = np.concatenate(feats, axis=0)
    return pool  # (N, 12)


def make_har70_today(pool: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return shape (3, 60, 12) — 3 hour-slots × 60 minutes × 12 features."""
    n = pool.shape[0]
    start = int(rng.integers(0, n))
    idx = (np.arange(180) + start) % n
    today = pool[idx]  # (180, 12)
    return today.reshape(3, 60, 12).astype(np.float32)


@torch.no_grad()
def collect_scores(model, dl, normalizer, device, har_pool, mode: str, seed=12345):
    """mode='id' uses ArWISE today as-is; mode='ood' replaces today with HAR-70+."""
    rng = np.random.default_rng(seed)
    scores = []
    for batch in dl:
        B = batch["history_minutes"].size(0)
        hist_np = batch["history_minutes"].numpy()
        today_np = batch["today_minutes"].numpy().copy()
        if mode == "ood":
            for i in range(B):
                today_np[i] = make_har70_today(har_pool, rng)
        hist_norm = torch.from_numpy(normalizer.transform(hist_np)).float().to(device)
        today_norm = torch.from_numpy(normalizer.transform(today_np)).float().to(device)
        with autocast_bf16(True):
            out = model.forward_replay(
                history_features_norm=hist_norm,
                today_features_norm=today_norm,
                day_offset=batch["day_offset"].to(device),
                slot_pos=batch["slot_pos"].to(device),
                day_type=batch["day_type"].to(device),
                history_mask=batch["history_mask"].to(device),
                today_mask=batch["today_mask"].to(device),
            )
        sc = out["anomaly_score"].float().squeeze(-1).cpu().numpy()
        scores.extend(sc.tolist())
    return np.array(scores)


@torch.no_grad()
def evaluate(ckpt_path, n_eval=200, seed=12345):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== {ckpt_path} ===", flush=True)
    normalizer = FeatureNormalizer.load("/data/ckpt/normalizer.pkl")

    ds = ArWISEReplayDataset(n_samples=n_eval)
    dl = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_arwise_replay)

    model = SISARoutineGuard().to(device)
    load_checkpoint(model, ckpt_path, strict=False)
    model.eval()

    har_pool = load_har70_pool()
    print(f"  HAR-70+ pool: {har_pool.shape[0]} minutes", flush=True)

    id_scores = collect_scores(model, dl, normalizer, device, har_pool, mode="id", seed=seed)
    ood_scores = collect_scores(model, dl, normalizer, device, har_pool, mode="ood", seed=seed)

    labels = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    scores = np.concatenate([id_scores, ood_scores])

    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    print(f"  ID score   mean={id_scores.mean():.4f}  std={id_scores.std():.4f}")
    print(f"  OOD score  mean={ood_scores.mean():.4f}  std={ood_scores.std():.4f}")
    print(f"  separation: {ood_scores.mean()-id_scores.mean():+.4f}")
    print(f"  AUC: {auc:.4f}   AP: {ap:.4f}")
    return {
        "auc": float(auc), "ap": float(ap),
        "id_mean": float(id_scores.mean()), "ood_mean": float(ood_scores.mean()),
        "sep": float(ood_scores.mean() - id_scores.mean()),
    }


if __name__ == "__main__":
    ckpts = []
    for name, path in [
        ("v5b", "/external/sisa-data/stage5_full_v5b.pt"),
        ("v6", "/external/sisa-data/stage5_full_v6.pt"),
        ("v7", "/data/ckpt/stage5_full.pt"),
    ]:
        if Path(path).exists():
            ckpts.append((name, path))
        else:
            print(f"  [skip] {name}: {path} not found")

    results = {}
    for name, path in ckpts:
        results[name] = evaluate(path, n_eval=200, seed=12345)

    print("\n=== HAR-70+ OOD COMPARISON ===")
    keys = list(results.keys())
    header = " " * 10 + "  ".join(f"{k:>8s}" for k in keys)
    print(header)
    for m in ["auc", "ap", "sep", "id_mean", "ood_mean"]:
        row = "  ".join(f"{results[k][m]:+.4f}" for k in keys)
        print(f"  {m:7s} {row}")

    with open("/data/eval_results/ood_har70_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved /data/eval_results/ood_har70_results.json")
