"""OOD AUC: synthetic anomaly vs normal — compare v5b ckpt vs v6 ckpt."""
import sys
sys.path.insert(0, "/workspace/sisa-routineguard")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score, average_precision_score

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.data.synthetic_anomaly import (
    inject_activity_drop, inject_prolonged_inactivity,
    inject_routine_time_shift, inject_walk_missing,
)
from src.models.full_model import SISARoutineGuard
from src.training.utils import autocast_bf16, load_checkpoint


REASONS = ["walk_missing", "prolonged_inactivity", "routine_time_shift", "activity_drop"]


def _inject(history, today, scenario, rng):
    if scenario == "walk_missing":
        today[1] = inject_walk_missing(today[1])
    elif scenario == "prolonged_inactivity":
        today[1] = inject_prolonged_inactivity(today[1])
    elif scenario == "routine_time_shift":
        history, today = inject_routine_time_shift(history, today)
    elif scenario == "activity_drop":
        today[1] = inject_activity_drop(today[1])
    return history, today


@torch.no_grad()
def evaluate(ckpt_path, n_eval=400, seed=12345):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== EVAL {ckpt_path} ===", flush=True)
    normalizer = FeatureNormalizer.load("/data/ckpt/normalizer.pkl")

    ds = ArWISEReplayDataset(n_samples=n_eval)
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_arwise_replay)

    model = SISARoutineGuard().to(device)
    load_checkpoint(model, ckpt_path, strict=False)
    model.eval()

    rng_global = np.random.default_rng(seed)
    scores, labels, reason_labels, reason_scores = [], [], [], []
    idx = 0
    for batch in dl:
        B = batch["history_minutes"].size(0)
        hist_np = batch["history_minutes"].numpy().copy()
        today_np = batch["today_minutes"].numpy().copy()
        anom_t, reason_t = [], []
        for i in range(B):
            r = np.random.default_rng(seed + idx)
            idx += 1
            if r.random() < 0.5:
                # normal
                anom_t.append(0.0); reason_t.append([0.0]*4)
            else:
                scen = REASONS[int(r.integers(0, 4))]
                hist_np[i], today_np[i] = _inject(hist_np[i], today_np[i], scen, r)
                anom_t.append(1.0)
                v = [0.0]*4; v[REASONS.index(scen)] = 1.0
                reason_t.append(v)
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
        rs = torch.sigmoid(out["reason_logit"].float()).cpu().numpy()
        scores.extend(sc.tolist())
        labels.extend(anom_t)
        reason_scores.append(rs)
        reason_labels.append(np.array(reason_t))

    scores = np.array(scores)
    labels = np.array(labels)
    reason_scores = np.concatenate(reason_scores, axis=0)
    reason_labels = np.concatenate(reason_labels, axis=0)

    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    pos_mean = float(scores[labels==1].mean())
    neg_mean = float(scores[labels==0].mean())
    sep = pos_mean - neg_mean

    print(f"  N normal={int((labels==0).sum())}  N anomaly={int((labels==1).sum())}")
    print(f"  anomaly_score(normal):  {neg_mean:.4f}")
    print(f"  anomaly_score(anomaly): {pos_mean:.4f}")
    print(f"  separation: {sep:+.4f}")
    print(f"  AUC: {auc:.4f}   AP: {ap:.4f}")
    print(f"  reason AUC per class:")
    for j, name in enumerate(REASONS):
        try:
            r_auc = roc_auc_score(reason_labels[:, j], reason_scores[:, j])
            print(f"    {name:24s} {r_auc:.4f}")
        except ValueError:
            print(f"    {name:24s} N/A")
    return {"auc": float(auc), "ap": float(ap), "sep": float(sep),
            "neg_mean": neg_mean, "pos_mean": pos_mean}


if __name__ == "__main__":
    results = {}
    for name, path in [
        ("v5b", "/external/sisa-data/stage5_full_v5b.pt"),
        ("v6", "/data/ckpt/stage5_full.pt"),
    ]:
        results[name] = evaluate(path, n_eval=400, seed=12345)

    print("\n=== COMPARISON ===")
    print(f"           v5b         v6          delta")
    for k in ["auc", "ap", "sep", "neg_mean", "pos_mean"]:
        d = results["v6"][k] - results["v5b"][k]
        print(f"  {k:8s}  {results['v5b'][k]:+.4f}    {results['v6'][k]:+.4f}    {d:+.4f}")
