"""Train + evaluate one backbone (SISA or Transformer) on SisFall fall-detection.

Fair comparison: same data split, hyperparameters, seed, optimizer, schedule —
only --backbone differs. Writes a JSON result for side-by-side comparison.

Metrics: ROC-AUC (primary, threshold-free), accuracy, F1 @0.5, on the held-out
subject-grouped TEST split. Also reports param count and wall-clock train time.
"""
import argparse, json, time, os
import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from backbone_compare.seqcls import SeqClassifier


def roc_auc(y_true, scores):
    y_true = np.asarray(y_true); scores = np.asarray(scores, dtype=np.float64)
    n_pos = (y_true == 1).sum(); n_neg = (y_true == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(scores)                       # average ranks (tie-safe)
    return float((r[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def f1_at(y_true, prob, thr=0.5):
    pred = (np.asarray(prob) >= thr).astype(int); y = np.asarray(y_true)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = float((pred == y).mean())
    return acc, f1, prec, rec


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval(); ys, ps = [], []
    for xb, yb in dl:
        logit = model(xb.to(device))
        ps.append(torch.sigmoid(logit).float().cpu().numpy()); ys.append(yb.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    acc, f1, prec, rec = f1_at(y, p)
    return {"auc": roc_auc(y, p), "acc": acc, "f1": f1, "prec": prec, "rec": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--d-state", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    d = np.load(args.data, allow_pickle=True)
    X, y, split = d["X"].astype(np.float32), d["y"].astype(np.int64), d["split"].astype(str)
    tr, va, te = split == "train", split == "val", split == "test"
    # z-normalize per channel using TRAIN stats only
    mu = X[tr].mean(axis=(0, 1), keepdims=True); sd = X[tr].std(axis=(0, 1), keepdims=True) + 1e-6
    Xn = (X - mu) / sd
    in_ch = X.shape[2]

    def loader(m, shuffle):
        ds = TensorDataset(torch.from_numpy(Xn[m]), torch.from_numpy(y[m]).float())
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, drop_last=False)
    tr_dl, va_dl, te_dl = loader(tr, True), loader(va, False), loader(te, False)

    model = SeqClassifier(args.backbone, in_ch, args.d_model, args.n_head,
                          args.n_layer, args.d_ff, args.d_state, max_len=X.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] params={n_params:,} ({n_params/1e6:.3f}M) device={gpu} "
          f"train={tr.sum()} val={va.sum()} test={te.sum()}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = max(len(tr_dl), 1) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    lossf = nn.BCEWithLogitsLoss()

    best_auc, best_state, best_ep, patience, hist = -1.0, None, -1, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for xb, yb in tr_dl:
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb.to(device)), yb.to(device))
            loss.backward(); opt.step(); sched.step()
        vm = evaluate(model, va_dl, device)
        hist.append({"epoch": ep, "val_auc": vm["auc"], "val_f1": vm["f1"], "val_acc": vm["acc"]})
        tag = ""
        if vm["auc"] > best_auc:
            best_auc, best_ep, patience = vm["auc"], ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = "  * best"
        else:
            patience += 1
        print(f"[{args.backbone}] ep={ep} loss={loss.item():.4f} "
              f"val_auc={vm['auc']:.4f} val_f1={vm['f1']:.4f} val_acc={vm['acc']:.4f}{tag}", flush=True)
        if patience >= args.patience:
            print(f"[{args.backbone}] early stop @ {ep}", flush=True); break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    test = evaluate(model, te_dl, device)
    print(f"[{args.backbone}] TEST auc={test['auc']:.4f} acc={test['acc']:.4f} "
          f"f1={test['f1']:.4f} prec={test['prec']:.4f} rec={test['rec']:.4f}", flush=True)

    result = {
        "backbone": args.backbone, "params": int(n_params), "gpu": gpu,
        "config": {k: getattr(args, k) for k in
                   ["d_model", "n_head", "n_layer", "d_ff", "d_state",
                    "epochs", "batch", "lr", "wd", "patience", "seed"]},
        "data": {"path": args.data, "in_ch": in_ch, "seq_len": int(X.shape[1]),
                 "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())},
        "best_epoch": best_ep, "best_val_auc": best_auc,
        "test": test, "train_time_sec": round(train_time, 1), "history": hist,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{args.backbone}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
