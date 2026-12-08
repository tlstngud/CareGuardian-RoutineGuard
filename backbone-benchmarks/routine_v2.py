"""HARD benchmark v2: SISA vs Transformer on realistic elderly routine monitoring.

vs v1 this adds:
  - NOISY NORMALS (day-to-day jitter, legit skips, off-days) -> false-alerts become
    non-zero -> H1 (personal vs population history) becomes measurable.
  - GRADUAL anomalies that develop over the 30-day window (progressive activity decline,
    circadian drift, nocturnal restlessness, daytime-sleep increase) -> require LONG-RANGE
    modelling of the history trajectory -> where SISA should beat a Transformer.
  - Relative/subtle acute anomalies grounded in each person's habit.
Reports anomaly AUC split by ACUTE vs GRADUAL, reason match, false-alert rate, and an
H1 ablation (--population_history) that swaps in other people's history.
"""
import argparse, json, time, os
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from backbone_compare.routine_compare import SeqEncoder, roc_auc, set_seed
from backbone_compare.common import RMSNorm

STATE_TO_ID = {"sleep": 0, "still": 0, "sedentary": 1, "light": 2, "walk": 3, "vigorous": 4}
ID_SLEEP, ID_SED, ID_LIGHT, ID_WALK = 0, 1, 2, 3
ACUTE = ["walk_missing", "prolonged_inactivity", "routine_time_shift", "activity_drop"]
GRADUAL = ["progressive_decline", "circadian_drift", "nocturnal_restlessness", "daytime_sleep_increase"]
REASON = ACUTE + GRADUAL
DECL_MAP = {"progressive_activity_decline": "progressive_decline", "progressive_walk_reduction": "progressive_decline",
            "circadian_drift_later": "circadian_drift", "increasing_nocturnal_activity": "nocturnal_restlessness",
            "increasing_daytime_sleep": "daytime_sleep_increase"}
MAGSTD, WALKF, ACTINT, STILL, ENTROPY = 7, 8, 9, 10, 11
_AR = np.arange(1440)


def _mark(m, s, e, val):
    s = int(round((s % 24) * 60)); e = int(round((e % 24) * 60))
    if s == e: return
    if s < e: m[s:e] = val
    else: m[s:] = val; m[:e] = val


def build_day(arch, off, var, act_scale, walk_jit, skip_prob, day_type, rng, decline=None, prog=0.0, dstr=1.0):
    m = np.full(1440, ID_SED, np.int8)
    for b in arch.get("blocks", []):
        if day_type not in b.get("day_types", ["weekday", "weekend"]): continue
        if rng.random() < skip_prob * 0.5: continue
        j = rng.normal(0, walk_jit) / 60.0
        _mark(m, b["start"] + j, b["end"] + j, STATE_TO_ID.get(b["state"], ID_SED))
    for s in arch.get("signature_routines", []):
        if day_type not in s.get("day_types", ["weekday", "weekend"]): continue
        if rng.random() <= float(s.get("regularity", 0.9)) * (1 - skip_prob):
            j = rng.normal(0, walk_jit) / 60.0
            _mark(m, s["hour"] + j, s["hour"] + j + max(1, int(s.get("minutes", 30))) / 60.0,
                  STATE_TO_ID.get(s["state"], ID_SED))
    sl = arch.get("sleep", {}).get(day_type, [23.0, 7.0])
    bed = float(sl[0]) + off + rng.normal(0, var * 0.6); wake = float(sl[1]) + off + rng.normal(0, var * 0.6)
    if decline == "circadian_drift": bed += prog * 2.5 * dstr; wake += prog * 2.5 * dstr
    _mark(m, bed, wake, ID_SLEEP)
    if arch.get("mobility") in ("low", "frail") or arch.get("age_group") in ("old_old", "oldest"):
        if rng.random() < 0.5:
            nap = 13 + rng.random() * 3; _mark(m, nap, nap + 0.5 + rng.random(), ID_SLEEP)
    # activity scaler (person generally more/less active)
    if act_scale < 0.95:
        dn = (m >= ID_LIGHT) & (rng.random(1440) < (1 - act_scale) * 0.6); m[dn] = ID_SED
    elif act_scale > 1.05:
        up = (m == ID_SED) & (rng.random(1440) < (act_scale - 1) * 0.5); m[up] = ID_LIGHT
    # gradual decline modifications
    if decline and prog > 0:
        if decline == "progressive_decline":
            f = (m >= ID_LIGHT) & (rng.random(1440) < prog * 0.85 * dstr); m[f] = ID_SED
            m[f & (rng.random(1440) < 0.3)] = ID_SLEEP
        elif decline == "nocturnal_restlessness":
            night = (_AR < 6 * 60) | (_AR >= 22 * 60)
            up = (m == ID_SLEEP) & night & (rng.random(1440) < prog * 0.5 * dstr); m[up] = ID_LIGHT
        elif decline == "daytime_sleep_increase":
            day = (_AR >= 9 * 60) & (_AR < 18 * 60)
            dn = day & (m <= ID_LIGHT) & (rng.random(1440) < prog * 0.6 * dstr); m[dn] = ID_SLEEP
    return m


class RoutineV2(Dataset):
    def __init__(self, pop_npz, arch_json, pools_npz, indiv_idx, n_samples,
                 population_history=False, seed=0, hard=False, days_back=30):
        p = np.load(pop_npz, allow_pickle=True)
        self.arch_id = p["arch_id"]; self.off = p["sleep_off"]; self.var = p["var"]
        self.act = p["act_scale"]; self.wjit = p["walk_jit"]; self.skip = p["skip_prob"]
        self.arch = json.load(open(arch_json))
        if isinstance(self.arch, dict): self.arch = self.arch.get("personas", [])
        pl = np.load(pools_npz, allow_pickle=True)
        self.pools = [pl[f"pool_{s}"] for s in ["sleep_still", "sedentary", "light", "walk", "vigorous"]]
        self.mean = pl["X_all"].mean(0).astype(np.float32); self.std = (pl["X_all"].std(0) + 1e-6).astype(np.float32)
        self.idx = np.asarray(indiv_idx); self.n = n_samples; self.seed = seed
        self.pop_hist = population_history
        self.hard = hard; self.dstr = 0.45 if hard else 1.0   # gradual-decline strength (hard=subtle)
        self.D = days_back                                     # history length in days (context-length axis)

    def __len__(self): return self.n

    def _feat(self, srow, rng):
        out = np.empty((srow.shape[0], 12), np.float32)
        for s in range(5):
            mm = srow == s; k = int(mm.sum())
            if k: out[mm] = self.pools[s][rng.integers(0, len(self.pools[s]), k)]
        return out

    def _params(self, ii):
        a = self.arch[int(self.arch_id[ii])]
        return a, float(self.off[ii]), float(self.var[ii]), float(self.act[ii]), float(self.wjit[ii]), float(self.skip[ii])

    def _slot(self, ii, day_glob, hour, rng, decline=None, prog=0.0):
        if hour < 0 or hour > 23: return np.zeros((60, 12), np.float32), 0.0
        a, off, var, act, wj, sk = self._params(ii)
        dt = "weekend" if (day_glob % 7) >= 5 else "weekday"
        if rng.random() < (self.skip[ii] * 0 + float(a.get("noise_profile", {}).get("offday_prob", 0.05))):
            day = build_day(a, off, var, act * 0.6, wj * 2, sk * 2, dt, rng)  # off-day = atypical-but-normal
        else:
            day = build_day(a, off, var, act, wj, sk, dt, rng, decline, prog, dstr=self.dstr)
        return self._feat(day[hour * 60:(hour + 1) * 60], rng), 1.0

    def _day_slots(self, ii, day_glob, h, rng, decline=None, prog=0.0):
        """Build the day ONCE; return ([3,60,12] feats, [3] mask) for hours {h-1,h,h+1}."""
        a, off, var, act, wj, sk = self._params(ii)
        dt = "weekend" if (day_glob % 7) >= 5 else "weekday"
        if rng.random() < float(a.get("noise_profile", {}).get("offday_prob", 0.05)):
            day = build_day(a, off, var, act * 0.6, wj * 2, sk * 2, dt, rng)        # off-day
        else:
            day = build_day(a, off, var, act, wj, sk, dt, rng, decline, prog, dstr=self.dstr)
        feats = np.zeros((3, 60, 12), np.float32); mask = np.zeros(3, np.float32)
        for si, hh in enumerate((h - 1, h, h + 1)):
            if 0 <= hh <= 23:
                feats[si] = self._feat(day[hh * 60:(hh + 1) * 60], rng); mask[si] = 1.0
        return feats, mask

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 7_000_003 + idx)
        ii = int(self.idx[rng.integers(0, len(self.idx))])
        a = self.arch[int(self.arch_id[ii])]
        decl_opts = [DECL_MAP[d] for d in a.get("decline_trajectories", []) if d in DECL_MAP]
        u = rng.random()
        kind = "normal" if u < 0.5 else ("acute" if (u < 0.75 or not decl_opts) else "gradual")
        reason = np.zeros(len(REASON), np.float32); anom = np.zeros(1, np.float32)

        D = self.D; t = D  # today = day index D (history = days 0..D-1, day_offset 0=oldest)
        decline = None; onset = 0
        if kind == "gradual":
            decline = decl_opts[rng.integers(0, len(decl_opts))]
            onset = int(rng.integers(0, max(1, int(0.6 * D))))   # decline starts within the window
            reason[4 + GRADUAL.index(decline)] = 1.0; anom[0] = 1.0

        # ★ query hour must be aligned to WHERE the signal manifests:
        #   nocturnal_restlessness -> night; circadian_drift -> near wake time;
        #   acute / progressive_decline / daytime_sleep -> a daytime signature hour;
        #   normal -> any hour (incl. night) so the model also learns normal nights.
        day_sig = [int(s["hour"]) for s in a.get("signature_routines", []) if 6 <= int(s["hour"]) <= 21]
        if decline == "nocturnal_restlessness":
            h = int(rng.choice([0, 1, 2, 3, 4, 23]))
        elif decline == "circadian_drift":
            sl = a.get("sleep", {}).get("weekday", [23.0, 7.0])
            h = int(np.clip(int(round(float(sl[1]))) + rng.integers(-1, 2), 5, 10))
        elif kind != "normal":
            h = int(rng.choice(day_sig)) if day_sig else int(rng.integers(8, 20))
        else:
            h = int(rng.integers(0, 24))

        # history: days 0..D-1 (build each day ONCE, extract {h-1,h,h+1})
        S = 3 * D
        hist = np.zeros((S, 60, 12), np.float32); hm = np.zeros(S, np.float32)
        doff = np.zeros(S, np.int64); spos = np.zeros(S, np.int64); dtyp = np.zeros(S, np.int64)
        for di in range(D):
            prog = np.clip((di - onset) / max(D - onset, 1), 0, 1) if decline else 0.0
            src = ii if not self.pop_hist else int(self.idx[rng.integers(0, len(self.idx))])
            feats, mask = self._day_slots(src, di, h, rng,
                                          decline if not self.pop_hist else None,
                                          prog if not self.pop_hist else 0.0)
            k = di * 3
            hist[k:k + 3] = feats; hm[k:k + 3] = mask
            doff[k:k + 3] = di; spos[k:k + 3] = (0, 1, 2); dtyp[k:k + 3] = 1 if (di % 7) >= 5 else 0

        # today (day D); gradual -> prog≈1
        prog_t = np.clip((t - onset) / max(D - onset, 1), 0, 1) if decline else 0.0
        today, tm = self._day_slots(ii, t, h, rng, decline, prog_t)

        if kind == "acute" and tm[1] > 0:
            r = int(rng.integers(0, 4)); reason[r] = 1.0; anom[0] = 1.0; c = today[1]
            if self.hard:
                # subtle, personal-baseline-RELATIVE deviations (no zeroing) — must be read
                # against the person's own history; overlaps normal day-to-day variation.
                if r == 0:    # walk reduced (not missing)
                    f = rng.uniform(0.4, 0.7); c[:, WALKF] *= f; c[:, ENTROPY] *= 0.5 + 0.5 * f
                elif r == 1:  # reduced activity (not full stillness)
                    f = rng.uniform(0.5, 0.75); c[:, MAGSTD] *= f; c[:, ACTINT] *= f
                    c[:, ENTROPY] *= 0.6 + 0.4 * f; c[:, STILL] += (1 - c[:, STILL]) * 0.4
                elif r == 2:  # partial time-shift (~half moves to h+1)
                    g = rng.uniform(0.4, 0.6)
                    today[2] = today[1].copy(); c[:, WALKF] *= 1 - g; c[:, ENTROPY] *= 1 - 0.5 * g
                elif r == 3:  # mild activity drop
                    f = rng.uniform(0.55, 0.8); c[:, MAGSTD] *= f; c[:, ACTINT] *= f; c[:, ENTROPY] *= 0.5 + 0.5 * f
            else:
                if r == 0: c[:, WALKF] = 0.0; c[:, ENTROPY] = 0.0
                elif r == 1:
                    c[:, MAGSTD] = 0.0; c[:, WALKF] = 0.0; c[:, ACTINT] = 0.0; c[:, ENTROPY] = 0.0; c[:, STILL] = 1.0
                elif r == 2:
                    today[2] = today[1].copy(); c2 = today[1]; c2[:, WALKF] = 0.0; c2[:, ENTROPY] = 0.0
                elif r == 3:
                    c[:, MAGSTD] *= 0.3; c[:, ACTINT] *= 0.3; c[:, ENTROPY] *= 0.5

        hist = (hist - self.mean) / self.std; today = (today - self.mean) / self.std
        kind_id = 0 if kind == "normal" else (1 if kind == "acute" else 2)
        return {"history_minutes": torch.from_numpy(hist), "today_minutes": torch.from_numpy(today),
                "day_offset": torch.from_numpy(doff), "slot_pos": torch.from_numpy(spos),
                "day_type": torch.from_numpy(dtyp), "history_mask": torch.from_numpy(hm),
                "today_mask": torch.from_numpy(tm), "anomaly": torch.from_numpy(anom),
                "reason": torch.from_numpy(reason), "kind": torch.tensor(kind_id)}


class RoutineNetV2(nn.Module):
    def __init__(self, backbone, d=128, h=4, d_ff=256, d_state=16, n_reason=8):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        self.slot_enc = SeqEncoder(backbone, d, h, 2, d_ff, d_state, max_len=64)
        self.day_emb = nn.Embedding(30, d); self.pos_emb = nn.Embedding(3, d); self.dt_emb = nn.Embedding(2, d)
        self.hist_enc = SeqEncoder(backbone, d, h, 2, d_ff, d_state, max_len=128)
        self.cross = nn.MultiheadAttention(d, h, batch_first=True)
        self.cnorm = RMSNorm(3 * d)
        self.anom_head = nn.Linear(3 * d, 1); self.reason_head = nn.Linear(3 * d, n_reason)

    def forward(self, b):
        B = b["history_minutes"].size(0)
        hm = self.adapter(b["history_minutes"]).reshape(B * 90, 60, -1)
        hslot = self.slot_enc(hm).reshape(B, 90, -1)
        hslot = hslot + self.day_emb(b["day_offset"]) + self.pos_emb(b["slot_pos"]) + self.dt_emb(b["day_type"])
        hctx = self.hist_enc(hslot, pool=False)
        tm = self.adapter(b["today_minutes"]).reshape(B * 3, 60, -1)
        tslot = self.slot_enc(tm).reshape(B, 3, -1)
        att, _ = self.cross(tslot, hctx, hctx, key_padding_mask=b["history_mask"] < 0.5)
        ctx = self.cnorm(torch.cat([att[:, 1], att[:, 0], att[:, 2]], dim=-1))
        return self.anom_head(ctx).squeeze(-1), self.reason_head(ctx)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval(); ya, pa, yr, pr, kd = [], [], [], [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        al, rl = model(b)
        pa.append(torch.sigmoid(al).cpu().numpy()); ya.append(b["anomaly"].squeeze(-1).cpu().numpy())
        pr.append((torch.sigmoid(rl) >= 0.5).cpu().numpy()); yr.append(b["reason"].cpu().numpy())
        kd.append(b["kind"].cpu().numpy())
    ya, pa = np.concatenate(ya), np.concatenate(pa); yr, pr = np.concatenate(yr), np.concatenate(pr); kd = np.concatenate(kd)
    norm = kd == 0; ac = kd == 1; gr = kd == 2
    def split_auc(mask):
        sel = norm | mask
        return roc_auc(ya[sel], pa[sel])
    anom = ya == 1
    rmatch = float((pr[anom] == yr[anom]).all(1).mean()) if anom.any() else float("nan")
    rec = {}
    for i, nm in enumerate(REASON):
        m = yr[:, i] == 1; rec[nm] = float(pr[m, i].mean()) if m.any() else float("nan")
    return {"auc_all": roc_auc(ya, pa), "auc_acute": split_auc(ac), "auc_gradual": split_auc(gr),
            "false_alert": float((pa[norm] >= 0.5).mean()) if norm.any() else float("nan"),
            "reason_match": rmatch, "reason_recall": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer"])
    ap.add_argument("--pop", default="./data/synth_routine/population_v2.npz")
    ap.add_argument("--arch", default="./data/synth_routine/archetypes_v2.json")
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population_history", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    N = len(np.load(args.pop, allow_pickle=True)["arch_id"])
    rng = np.random.default_rng(123); perm = rng.permutation(N)
    tr, va, te = perm[:int(.8 * N)], perm[int(.8 * N):int(.9 * N)], perm[int(.9 * N):]
    mk = lambda idx, ns, sd, ph=False: DataLoader(
        RoutineV2(args.pop, args.arch, args.pools, idx, ns, population_history=ph, seed=sd),
        batch_size=args.batch, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    tr_dl = mk(tr, args.steps * args.batch, 1); va_dl = mk(va, 2500, 2); te_dl = mk(te, 4000, 3)

    model = RoutineNetV2(args.backbone).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] params={npar:,} ({npar/1e6:.3f}M) gpu={gpu} N={N} pop_hist={args.population_history}", flush=True)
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
        hist.append({"epoch": ep, **{k: vm[k] for k in ("auc_all", "auc_gradual", "false_alert", "reason_match")}})
        ag = 0.0 if np.isnan(vm["auc_gradual"]) else vm["auc_gradual"]
        score = ag + vm["reason_match"] - vm["false_alert"]
        tag = ""
        if best_state is None or score > best:
            best, best_ep, pat = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; tag = " *"
        else: pat += 1
        print(f"[{args.backbone}] ep={ep} loss={loss.item():.3f} auc_all={vm['auc_all']:.4f} "
              f"auc_grad={vm['auc_gradual']:.4f} false_alert={vm['false_alert']:.3f} rmatch={vm['reason_match']:.3f}{tag}", flush=True)
        if pat >= args.patience:
            print(f"[{args.backbone}] early stop @ {ep}", flush=True); break
    ttime = time.time() - t0
    model.load_state_dict(best_state)
    test = evaluate(model, te_dl, device)
    # H1: evaluate same model with population history
    te_pop = mk(te, 4000, 3, ph=True); test_pop = evaluate(model, te_pop, device)
    print(f"[{args.backbone}] TEST auc_all={test['auc_all']:.4f} auc_acute={test['auc_acute']:.4f} "
          f"auc_grad={test['auc_gradual']:.4f} false_alert={test['false_alert']:.3f} rmatch={test['reason_match']:.3f}", flush=True)
    print(f"[{args.backbone}] H1(pop-hist) auc_grad={test_pop['auc_gradual']:.4f} false_alert={test_pop['false_alert']:.3f}", flush=True)
    res = {"backbone": args.backbone, "params": int(npar), "config": vars(args),
           "best_epoch": best_ep, "test": test, "test_population_history": test_pop,
           "train_time_sec": round(ttime, 1), "history": hist}
    os.makedirs(os.path.dirname(args.out), exist_ok=True); json.dump(res, open(args.out, "w"), indent=2)
    print(f"[{args.backbone}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
