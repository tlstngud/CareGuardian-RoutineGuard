"""SISA vs Transformer on the PROJECT'S REAL TASK: personal-routine-deviation detection.

Mirrors RoutineGuard forward_replay: encode a person's personal 30-day history
(90 slots x 60 min) and today {h-1,h,h+1}; today cross-attends history; predict
anomaly + 4 reason tags. The backbone (SISA vs Transformer) is swapped ONLY in the
long-range sequence encoders (60-min slot encoder + 90-slot history encoder) — where
the architecture's long-context claim actually lives. Everything else is identical.

Data: synthetic personal routines (gen_routine_states.py) with REAL feature vectors
sampled per behavioural state (extract_real_pools.py). Person-grouped split.
"""
import argparse, json, time, os
import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from backbone_compare.common import precompute_rope_freqs, RMSNorm
from backbone_compare.sisa import SISALayer
from backbone_compare.transformer import TransformerLayer

REASON = ["walk_missing", "prolonged_inactivity", "routine_time_shift", "activity_drop"]
# feature indices (schema)
MAGSTD, WALKF, ACTINT, STILL, ENTROPY = 7, 8, 9, 10, 11


# ───────────────────────── data ─────────────────────────
class RoutineDataset(Dataset):
    def __init__(self, states_npz, pools_npz, persona_ids, n_samples, anomaly_ratio=0.5, seed=0):
        d = np.load(states_npz, allow_pickle=True)
        self.states = d["states"]            # [P,D,24,60] int8
        self.day_type = d["day_type"]        # [P,D]
        self.sig_hours = d["sig_hours"]      # [P,24]
        self.sig_state = d["sig_state"]      # [P,24]
        self.D = int(d["days"])
        pid_all = d["persona_id"]
        self.idxs = np.array([i for i, p in enumerate(pid_all) if p in persona_ids])
        pl = np.load(pools_npz, allow_pickle=True)
        self.pools = [pl[f"pool_{s}"] for s in ["sleep_still", "sedentary", "light", "walk", "vigorous"]]
        self.mean = pl["X_all"].mean(0).astype(np.float32)
        self.std = (pl["X_all"].std(0) + 1e-6).astype(np.float32)
        self.n = n_samples; self.ar = anomaly_ratio; self.seed = seed

    def __len__(self): return self.n

    def _feats(self, state_row, rng):           # [60] -> [60,12] real vectors
        out = np.empty((state_row.shape[0], 12), np.float32)
        for s in range(5):
            m = state_row == s; k = int(m.sum())
            if k:
                out[m] = self.pools[s][rng.integers(0, len(self.pools[s]), k)]
        return out

    def _slot(self, pi, d, h, rng):             # one (day,hour) slot -> [60,12], valid
        if h < 0 or h > 23:
            return np.zeros((60, 12), np.float32), 0.0
        return self._feats(self.states[pi, d, h], rng), 1.0

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 2_000_003 + idx)
        pi = int(self.idxs[rng.integers(0, len(self.idxs))])
        is_anom = rng.random() < self.ar
        reason = -1
        # choose query hour: anomalies prefer a signature hour (personal habit)
        sig = np.where(self.sig_hours[pi] == 1)[0]
        if is_anom and len(sig):
            reason = int(rng.integers(0, 4))
            cand = [h for h in sig if (reason in (0, 2)) == (self.sig_state[pi, h] in (3, 4))]
            h = int(rng.choice(cand if cand else sig))
        else:
            h = int(rng.integers(6, 23))
            if is_anom:
                reason = int(rng.integers(0, 4))
        if reason == 2 and h >= 23:   # time_shift needs h+1
            h = min(h, 22)
        t = int(rng.integers(30, self.D))

        # history: 30 days x {h-1,h,h+1}
        hist = np.zeros((90, 60, 12), np.float32); hmask = np.zeros(90, np.float32)
        doff = np.zeros(90, np.int64); spos = np.zeros(90, np.int64); dtyp = np.zeros(90, np.int64)
        k = 0
        for di, d in enumerate(range(t - 30, t)):
            for si, hh in enumerate((h - 1, h, h + 1)):
                f, v = self._slot(pi, d, hh, rng)
                hist[k] = f; hmask[k] = v; doff[k] = di; spos[k] = si
                dtyp[k] = int(self.day_type[pi, d]); k += 1

        # today
        today = np.zeros((3, 60, 12), np.float32); tmask = np.zeros(3, np.float32)
        for si, hh in enumerate((h - 1, h, h + 1)):
            f, v = self._slot(pi, t, hh, rng); today[si] = f; tmask[si] = v

        # anomaly injection on TODAY center (index 1), raw features (relative to persona habit)
        a = np.zeros(1, np.float32); rvec = np.zeros(4, np.float32)
        if is_anom and reason >= 0 and tmask[1] > 0:
            a[0] = 1.0; rvec[reason] = 1.0
            c = today[1]
            if reason == 0:      # walk_missing
                c[:, WALKF] = 0.0; c[:, ENTROPY] = 0.0
            elif reason == 1:    # prolonged_inactivity
                c[:, MAGSTD] = 0.0; c[:, WALKF] = 0.0; c[:, ACTINT] = 0.0
                c[:, ENTROPY] = 0.0; c[:, STILL] = 1.0
            elif reason == 2:    # routine_time_shift: center pattern -> h+1
                today[2] = today[1].copy()
                c2 = today[1]; c2[:, WALKF] = 0.0; c2[:, ENTROPY] = 0.0
            elif reason == 3:    # activity_drop
                c[:, MAGSTD] *= 0.3; c[:, ACTINT] *= 0.3; c[:, ENTROPY] *= 0.5

        # z-normalize
        hist = (hist - self.mean) / self.std
        today = (today - self.mean) / self.std
        return {
            "history_minutes": torch.from_numpy(hist), "today_minutes": torch.from_numpy(today),
            "day_offset": torch.from_numpy(doff), "slot_pos": torch.from_numpy(spos),
            "day_type": torch.from_numpy(dtyp), "history_mask": torch.from_numpy(hmask),
            "today_mask": torch.from_numpy(tmask),
            "anomaly": torch.from_numpy(a), "reason": torch.from_numpy(rvec),
        }


# ───────────────────────── model ─────────────────────────
class SeqEncoder(nn.Module):
    """Stack of backbone layers + mean-pool -> one embedding per sequence."""
    def __init__(self, backbone, d, h, n_layer, d_ff, d_state, max_len=128):
        super().__init__()
        if backbone == "sisa":
            self.layers = nn.ModuleList([SISALayer(d, h, d_state, d_ff) for _ in range(n_layer)])
        else:
            self.layers = nn.ModuleList([TransformerLayer(d, h, d_ff) for _ in range(n_layer)])
        self.norm = RMSNorm(d)
        cos, sin = precompute_rope_freqs(d // h, max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, pool=True):           # x [N,L,d]
        L = x.size(1)
        for lyr in self.layers:
            x = lyr(x, self.cos[:L], self.sin[:L])
        x = self.norm(x)
        return x.mean(1) if pool else x


class RoutineNet(nn.Module):
    def __init__(self, backbone, d=128, h=4, d_ff=256, d_state=16):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        self.slot_enc = SeqEncoder(backbone, d, h, 2, d_ff, d_state, max_len=64)
        self.day_emb = nn.Embedding(30, d); self.pos_emb = nn.Embedding(3, d); self.dt_emb = nn.Embedding(2, d)
        self.hist_enc = SeqEncoder(backbone, d, h, 2, d_ff, d_state, max_len=128)
        self.cross = nn.MultiheadAttention(d, h, batch_first=True)
        self.cnorm = RMSNorm(3 * d)
        self.anom_head = nn.Linear(3 * d, 1); self.reason_head = nn.Linear(3 * d, 4)

    def forward(self, b):
        B = b["history_minutes"].size(0)
        hm = self.adapter(b["history_minutes"]).reshape(B * 90, 60, -1)   # history minutes
        hslot = self.slot_enc(hm).reshape(B, 90, -1)
        hslot = hslot + self.day_emb(b["day_offset"]) + self.pos_emb(b["slot_pos"]) + self.dt_emb(b["day_type"])
        hctx = self.hist_enc(hslot, pool=False)                            # [B,90,d]

        tm = self.adapter(b["today_minutes"]).reshape(B * 3, 60, -1)
        tslot = self.slot_enc(tm).reshape(B, 3, -1)                        # [B,3,d]

        kpm = b["history_mask"] < 0.5                                      # [B,90] True=pad
        att, _ = self.cross(tslot, hctx, hctx, key_padding_mask=kpm)       # today attends history
        # head sees center + both neighbors (h-1,h,h+1) so it can tell
        # routine_time_shift (activity moved to h+1) from walk_missing (gone entirely) — H2.
        ctx = self.cnorm(torch.cat([att[:, 1], att[:, 0], att[:, 2]], dim=-1))
        return self.anom_head(ctx).squeeze(-1), self.reason_head(ctx)


# ───────────────────────── train/eval ─────────────────────────
def roc_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = (y == 1).sum(), (y == 0).sum()
    if npos == 0 or nneg == 0: return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def set_seed(s): np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval(); ya, pa, yr, pr = [], [], [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        al, rl = model(b)
        pa.append(torch.sigmoid(al).cpu().numpy()); ya.append(b["anomaly"].squeeze(-1).cpu().numpy())
        pr.append((torch.sigmoid(rl) >= 0.5).cpu().numpy()); yr.append(b["reason"].cpu().numpy())
    ya, pa = np.concatenate(ya), np.concatenate(pa)
    yr, pr = np.concatenate(yr), np.concatenate(pr)
    # reason-tag match on true anomalies (project metric ≥70%)
    anom = ya == 1
    rmatch = float((pr[anom] == yr[anom]).all(1).mean()) if anom.any() else float("nan")
    # per-reason recall
    rec = {}
    for i, nm in enumerate(REASON):
        m = yr[:, i] == 1
        rec[nm] = float(pr[m, i].mean()) if m.any() else float("nan")
    # false-alert rate on NORMAL samples (anomaly prob>=0.5)
    norm = ya == 0
    fpr = float((pa[norm] >= 0.5).mean()) if norm.any() else float("nan")
    acc = float(((pa >= 0.5).astype(int) == ya).mean())
    return {"anom_auc": roc_auc(ya, pa), "anom_acc": acc, "reason_match": rmatch,
            "false_alert_rate": fpr, "reason_recall": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer"])
    ap.add_argument("--states", default="./data/synth_routine/routine_states.npz")
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    d = np.load(args.states, allow_pickle=True); pids = list(d["persona_id"])
    rng = np.random.default_rng(123); order = np.array(pids); rng.shuffle(order)
    n = len(order); tr = set(order[:int(.7 * n)]); va = set(order[int(.7 * n):int(.85 * n)]); te = set(order[int(.85 * n):])
    mk = lambda ids, ns, sd: DataLoader(RoutineDataset(args.states, args.pools, ids, ns, seed=sd),
                                        batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)
    tr_dl = mk(tr, args.steps * args.batch, 1); va_dl = mk(va, 2000, 2); te_dl = mk(te, 3000, 3)

    model = RoutineNet(args.backbone).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] params={npar:,} ({npar/1e6:.3f}M) gpu={gpu} "
          f"persons train/val/test={len(tr)}/{len(va)}/{len(te)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(tr_dl) * args.epochs)
    bce = nn.BCEWithLogitsLoss()

    best, best_state, best_ep, pat, hist = -1, None, -1, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for b in tr_dl:
            b = {k: v.to(device) for k, v in b.items()}
            al, rl = model(b)
            loss = bce(al, b["anomaly"].squeeze(-1)) + bce(rl, b["reason"])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        vm = evaluate(model, va_dl, device)
        hist.append({"epoch": ep, **{k: vm[k] for k in ("anom_auc", "reason_match", "false_alert_rate")}})
        score = vm["anom_auc"] + vm["reason_match"]   # joint selection
        tag = ""
        if score > best:
            best, best_ep, pat = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; tag = " *"
        else: pat += 1
        print(f"[{args.backbone}] ep={ep} loss={loss.item():.3f} val_auc={vm['anom_auc']:.4f} "
              f"reason_match={vm['reason_match']:.3f} false_alert={vm['false_alert_rate']:.3f}{tag}", flush=True)
        if pat >= args.patience:
            print(f"[{args.backbone}] early stop @ {ep}", flush=True); break
    ttime = time.time() - t0

    model.load_state_dict(best_state)
    test = evaluate(model, te_dl, device)
    print(f"[{args.backbone}] TEST auc={test['anom_auc']:.4f} reason_match={test['reason_match']:.3f} "
          f"false_alert={test['false_alert_rate']:.3f} recall={test['reason_recall']}", flush=True)

    res = {"backbone": args.backbone, "params": int(npar), "gpu": gpu,
           "config": {k: getattr(args, k) for k in ["epochs", "steps", "batch", "lr", "patience", "seed"]},
           "best_epoch": best_ep, "test": test, "train_time_sec": round(ttime, 1), "history": hist}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[{args.backbone}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
