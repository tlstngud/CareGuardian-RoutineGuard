"""Speed / memory benchmark for the compact models vs the 444M models (design doc compact_design.md section 3).

Run on GPU0 with nothing else of ours on it (scripts/run_compact.sh bench checks that):

    python scripts/bench_compact.py --json-out .../results/bench.json --md-out .../results/bench.md \
        [--ckpt S10_sisa=/path/decline_S10_sisa_s0.pt ...] [--iters 50] [--warmup 10] [--cpu-iters 50]

1. 444M step profile (v7 path, sisa_sac T1): isolated fwd+bwd time of feature_adapter (93 hours x 60 minutes),
   hourslot_encoder (90 history hours unmasked + 3 today hours masked) and history path + heads (forward_slot with
   the hour encoder stubbed by precomputed leaf tensors), batch 4, bf16 autocast. Headline shares are of the
   full fwd+bwd, with rest = full - adapter - hour (the residual): the isolated "rest" is launch-bound and
   overlaps the hour encoder's GPU work inside a full step, so the sum of isolated pieces overstates it.
2. Training step (fwd + bwd + clip 1.0 + AdamW step), batch 4, bf16, random inputs, for 444M v7, 444M sisa T1 and
   S10 / S5 x {sisa, v7}; SAC models with triton_fused and with torch. Also the trainer's CPU data cost
   (decline make_batch + normalizer for one batch of 4), which the trainers' s/step includes.
3. Deployment inference = forward_slot at batch 1: today's 3 hours (adapter + hour encoder) + 90 precomputed
   history slot embeddings (the RAG store) + history path + heads. GPU bf16, eager (no CUDA graph / compile):
   (a) fp32 weights + bf16 autocast (weights re-cast every call) and (b) bf16 weights, no autocast; SAC models
   with triton_fused and torch. CPU fp32 with 4 threads (torch path, the Jetson proxy); peak GPU memory.
   CUDA-graph capture of forward_slot is not possible as the code stands (host syncs: the reader's day_offset
   order check and v7's all-invalid-hour check), so launch overhead is still in these numbers.
4. SAC kernel check on trained checkpoints (--ckpt TAG=PATH): triton_fused vs torch (both bf16) and vs torch
   fp32 on the decline test eval batches (max |d logit|, max |d score|), and forward_replay speed of each.
   PASS iff max|d logit fused - fp32| <= 2 * max|d logit torch_bf16 - fp32| + 1e-3 (fused is no worse than bf16
   noise); a FAIL makes the exit code 1 (after the outputs are written).

Every timing is the median (plus p10 / p90) of --iters timed iterations after --warmup untimed ones (CUDA events
on GPU, perf_counter on CPU). Random weights for 1-3 (speed does not depend on the values).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models import factory  # noqa: E402
from src.models.factory import READER_PRESETS, build_model, load_for_eval, sac_modules  # noqa: E402

B = 4
KERNEL_EPS = 1e-3          # kernel check: |fused - fp32| <= 2 |torch bf16 - fp32| + KERNEL_EPS (max over logits)
DO = np.repeat(np.arange(30, dtype=np.int64), 3)
SP = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DT = ((0 - (30 - DO)) % 7).astype(np.int64)
POOL = "./data/synth_routine/real_state_pools.npz"
NORM = "/data/ckpt/normalizer.pkl"


def model_specs(skip_444m: bool, families=("sisa", "v7")):
    specs = []
    if not skip_444m:
        specs += [("444M_v7", {"history_path": "v7"}),
                  ("444M_sisa_T1", {"history_path": "sisa_sac", "reader": dict(READER_PRESETS["A"])})]
    for p in ("S10", "S5"):
        for f in families:
            specs.append((f"{p}_{f}", {"family": "compact", "preset": p, "hour": f}))
    return specs


def impls_for(model):
    return ("triton_fused", "torch") if sac_modules(model) else ("n/a",)


def set_impl(model, impl):
    for m in sac_modules(model).values():
        m.set_attn_impl(impl)


def stats(ts):
    a = np.asarray(ts, dtype=np.float64)
    return {"median_s": float(np.median(a)), "p10_s": float(np.percentile(a, 10)), "p90_s": float(np.percentile(a, 90)),
            "mean_s": float(a.mean()), "n": int(a.size)}


def time_cuda(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    return stats(ts)


def time_cpu(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return stats(ts)


def replay_batch(dev, seed=0, bs=B):
    g = torch.Generator().manual_seed(seed)
    kw = dict(today_features_norm=torch.randn(bs, 3, 60, 12, generator=g),
              day_offset=torch.from_numpy(np.tile(DO, (bs, 1))), slot_pos=torch.from_numpy(np.tile(SP, (bs, 1))),
              day_type=torch.from_numpy(np.tile(DT, (bs, 1))), history_mask=torch.ones(bs, 90),
              today_mask=torch.ones(bs, 3, 60))
    hn = torch.randn(bs, 90, 60, 12, generator=g)
    y = (torch.rand(bs, generator=g) > 0.5).float()
    return hn.to(dev), {k: v.to(dev) for k, v in kw.items()}, y.to(dev)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------------------------- 1. profile
class _Stub(nn.Module):
    def __init__(self, e, m, out_dim):
        super().__init__()
        self.e, self.m, self.out_dim = e, m, out_dim

    def forward(self, x, mask=None):
        return self.e, self.m


def profile_444m(name, arch, iters, warmup, dev):
    torch.manual_seed(0)
    model = build_model(arch).to(dev).train()
    if sac_modules(model):
        set_impl(model, "triton_fused")
    hn, kw, y = replay_batch(dev)
    bce = nn.BCEWithLogitsLoss()
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    ad, hs = model.feature_adapter, model.hourslot_encoder
    d_in, d_h = ad.out_dim, hs.out_dim
    x_ad = torch.cat([hn.reshape(-1, 12), kw["today_features_norm"].reshape(-1, 12)], 0)       # 93 x 60 x B minutes
    g_ad = torch.randn(x_ad.shape[0], d_in, device=dev)

    def adapter_fb():
        model.zero_grad(set_to_none=True)
        with ac():
            out = ad(x_ad)
        out.float().backward(g_ad)

    xh = torch.randn(B * 90, 60, d_in, device=dev, requires_grad=True)
    xt = torch.randn(B * 3, 60, d_in, device=dev, requires_grad=True)
    mt = torch.ones(B * 3, 60, device=dev)
    g1, g2, g3 = (torch.randn(B * 90, d_h, device=dev), torch.randn(B * 3, d_h, device=dev),
                  torch.randn(B * 3, 60, d_h, device=dev))

    def hour_fb():
        model.zero_grad(set_to_none=True); xh.grad = None; xt.grad = None
        with ac():
            eh, _ = hs(xh)
            et, st = hs(xt, mt)
        ((eh.float() * g1).sum() + (et.float() * g2).sum() + (st.float() * g3).sum()).backward()

    e_t = torch.randn(B * 3, d_h, device=dev, requires_grad=True)
    m_t = torch.randn(B * 3, 60, d_h, device=dev, requires_grad=True)
    h_e = torch.randn(B, 90, d_h, device=dev, requires_grad=True)
    t_min = torch.randn(B, 3, 60, d_in, device=dev)

    def rest_fb():
        model.zero_grad(set_to_none=True); e_t.grad = None; m_t.grad = None; h_e.grad = None
        with ac():
            o = model.forward_slot(today_neighbor_min_embeds=t_min, today_mask=kw["today_mask"], history_slot_embeds=h_e,
                                   day_offset=kw["day_offset"], slot_pos=kw["slot_pos"], day_type=kw["day_type"],
                                   history_mask=kw["history_mask"])
            loss = bce(o["anomaly_logit"].squeeze(-1), y)
        loss.backward()

    def full_fb():
        model.zero_grad(set_to_none=True)
        with ac():
            o = model.forward_replay(history_features_norm=hn, **kw)
            loss = bce(o["anomaly_logit"].squeeze(-1), y)
        loss.backward()

    res = {"adapter": time_cuda(adapter_fb, iters, warmup), "hourslot_encoder": time_cuda(hour_fb, iters, warmup)}
    model.hourslot_encoder = _Stub(e_t, m_t, d_h)
    try:
        res["history_path_heads"] = time_cuda(rest_fb, iters, warmup)
    finally:
        model.hourslot_encoder = hs
    res["full_fwd_bwd"] = time_cuda(full_fb, iters, warmup)
    tot = sum(res[k]["median_s"] for k in ("adapter", "hourslot_encoder", "history_path_heads"))
    res["share_of_sum"] = {k: res[k]["median_s"] / tot for k in ("adapter", "hourslot_encoder", "history_path_heads")}
    res["sum_isolated_s"] = tot
    res["residual_rest_s"] = res["full_fwd_bwd"]["median_s"] - res["adapter"]["median_s"] - res["hourslot_encoder"]["median_s"]
    full = res["full_fwd_bwd"]["median_s"]
    res["share_of_full"] = {"adapter": res["adapter"]["median_s"] / full,
                            "hourslot_encoder": res["hourslot_encoder"]["median_s"] / full,
                            "rest_residual": res["residual_rest_s"] / full}
    del model; free()
    return res


# ---------------------------------------------------------------------------------------------- 2. train step
def train_step_bench(name, arch, impl, iters, warmup, dev):
    torch.manual_seed(0)
    model = build_model(arch).to(dev).train()
    if impl != "n/a":
        set_impl(model, impl)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    hn, kw, y = replay_batch(dev)
    bce = nn.BCEWithLogitsLoss()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model.forward_replay(history_features_norm=hn, **kw)
            loss = bce(o["anomaly_logit"].squeeze(-1), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    step(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    r = time_cuda(step, iters, warmup)
    r["peak_mem_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
    r["params"] = n_params(model)
    r["impl"] = impl
    del model, opt; free()
    return r


def data_cost(iters):
    """The trainers' per-step CPU work: decline make_batch(bs 4) + normalizer.transform of H and T."""
    try:
        import personal_finetune_decline as pfd
        from src.data.normalization import FeatureNormalizer
        R = np.load(POOL)["X_all"].astype(np.float32); R = R[~np.isnan(R).any(axis=1)]
        norm = FeatureNormalizer.load(NORM)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    rng = np.random.default_rng(1); pids = np.arange(4000)

    def fn():
        H, T, y, _ = pfd.make_batch(R, pids, rng, B)
        norm.transform(H); norm.transform(T)

    return time_cpu(fn, iters, 2)


# ---------------------------------------------------------------------------------------------- 3. deployment
def deploy_fn(model, dev, autocast, dtype=torch.float32):
    """forward_slot at batch 1; ``dtype`` = the float inputs' dtype (bf16 for a bf16-weight model)."""
    g = torch.Generator().manual_seed(1)
    tn = torch.randn(1, 3, 60, 12, generator=g).to(dev, dtype)
    tmask = torch.ones(1, 3, 60, device=dev, dtype=dtype)
    hist = torch.randn(1, 90, model.hourslot_encoder.out_dim, generator=g).to(dev, dtype)
    kw = dict(day_offset=torch.from_numpy(DO[None]).to(dev), slot_pos=torch.from_numpy(SP[None]).to(dev),
              day_type=torch.from_numpy(DT[None]).to(dev), history_mask=torch.ones(1, 90, device=dev, dtype=dtype))

    @torch.no_grad()
    def fn():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            t_min = model.feature_adapter(tn.reshape(-1, 12)).reshape(1, 3, 60, -1)
            return model.forward_slot(today_neighbor_min_embeds=t_min, today_mask=tmask, history_slot_embeds=hist, **kw)
    return fn


def deploy_bench(name, arch, iters, warmup, cpu_iters, dev, threads):
    torch.manual_seed(0)
    model = build_model(arch).eval()
    out = {"params": n_params(model), "weights_fp32_mib": n_params(model) * 4 / 2**20, "gpu_bf16": {}, "cpu_fp32": {},
           "gpu_bf16_weights": {}, "gpu_mode": "eager; gpu_bf16 = fp32 weights + bf16 autocast, "
                                               "gpu_bf16_weights = model.to(bfloat16), no autocast"}

    def gpu_time(m, impl, autocast, dtype):
        if impl != "n/a":
            set_impl(m, impl)
        fn = deploy_fn(m, dev, autocast, dtype)
        fn(); torch.cuda.synchronize()
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        r = time_cuda(fn, iters, warmup)
        r["peak_mem_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20
        r["peak_activation_mib"] = (torch.cuda.max_memory_allocated(dev) - base) / 2**20
        return r

    model = model.to(dev)
    for impl in impls_for(model):
        out["gpu_bf16"][impl] = gpu_time(model, impl, True, torch.float32)
    mb = copy.deepcopy(model).to(torch.bfloat16)          # SAC keeps lambda_raw fp32 under .to() by design
    for impl in impls_for(mb):
        try:
            out["gpu_bf16_weights"][impl] = gpu_time(mb, impl, False, torch.bfloat16)
        except Exception as e:  # noqa: BLE001 - a variant that does not run is reported, not fatal
            out["gpu_bf16_weights"][impl] = {"error": f"{type(e).__name__}: {e}"[:300]}
    del mb; free()
    model = model.cpu()
    if sac_modules(model):
        set_impl(model, "torch")
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        out["cpu_fp32"] = time_cpu(deploy_fn(model, "cpu", False), cpu_iters, max(2, warmup // 5))
        out["cpu_fp32"]["threads"] = threads
    finally:
        torch.set_num_threads(old)
    del model; free()
    return out


# ---------------------------------------------------------------------------------------------- 4. kernel check
def kernel_check(tag, path, dev, n_batches, iters, warmup):
    import eval_history_suite as ehs
    from src.data.normalization import FeatureNormalizer

    model, info = load_for_eval(path, dev, attn_impl="triton_fused")
    if not sac_modules(model):
        return {"tag": tag, "skipped": "no SAC module"}
    mod, evalset = ehs.build_evalset("decline", n_batches)
    norm = FeatureNormalizer.load(NORM)
    batches = []
    for H, T, y, k in evalset:
        hn = torch.from_numpy(norm.transform(H)).float().to(dev)
        tn = torch.from_numpy(norm.transform(T)).float().to(dev)
        kw = mod.to_kw(H.shape[0], torch.device(dev), tn)
        batches.append((hn, kw))

    @torch.no_grad()
    def run(impl, autocast):
        set_impl(model, impl)
        lo, sc = [], []
        for hn, kw in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                o = model.forward_replay(history_features_norm=hn, **kw)
            lo.append(o["anomaly_logit"].float().squeeze(-1)); sc.append(o["anomaly_score"].float().squeeze(-1))
        return torch.cat(lo), torch.cat(sc)

    lf, sf = run("triton_fused", True)
    lt, st = run("torch", True)
    l32, s32 = run("torch", False)
    res = {"tag": tag, "ckpt": os.path.abspath(path), "arch": info["arch"], "n": int(lf.numel()),
           "max_d_logit_fused_vs_torch_bf16": float((lf - lt).abs().max()),
           "max_d_logit_fused_vs_torch_fp32": float((lf - l32).abs().max()),
           "max_d_logit_torch_bf16_vs_fp32": float((lt - l32).abs().max()),
           "max_d_score_fused_vs_torch_fp32": float((sf - s32).abs().max()),
           "logit_range": [float(l32.min()), float(l32.max())]}
    res["threshold"] = 2 * res["max_d_logit_torch_bf16_vs_fp32"] + KERNEL_EPS
    res["pass"] = bool(res["max_d_logit_fused_vs_torch_fp32"] <= res["threshold"])
    hn, kw = batches[0]
    speed = {}
    for impl in ("triton_fused", "torch"):
        set_impl(model, impl)

        @torch.no_grad()
        def fwd():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model.forward_replay(history_features_norm=hn, **kw)
        speed[impl] = time_cuda(fwd, iters, warmup)
    res["forward_replay_b4"] = speed
    res["fused_speedup"] = speed["torch"]["median_s"] / speed["triton_fused"]["median_s"]
    del model; free()
    return res


# ---------------------------------------------------------------------------------------------- report
def to_md(R):
    L = ["# bench_compact", "", f"device {R['device']}, torch {R['torch']}, iters {R['iters']} (median), "
         f"warmup {R['warmup']}, batch {B}, bf16 autocast", ""]
    if R.get("profile_444m"):
        L += ["## 1. 444M step profile (fwd+bwd, batch 4; shares of the full step, rest = residual)", "",
              "| model | full fwd+bwd s | adapter s | hourslot s | rest (residual) s | share adapter / hour / rest | "
              "isolated history+heads s |", "|---|---|---|---|---|---|---|"]
        for n, r in R["profile_444m"].items():
            sh = r.get("share_of_full") or {}
            L.append(f"| {n} | {r['full_fwd_bwd']['median_s']:.4f} | {r['adapter']['median_s']:.4f} | "
                     f"{r['hourslot_encoder']['median_s']:.4f} | {r['residual_rest_s']:.4f} | "
                     f"{sh.get('adapter', float('nan')):.1%} / {sh.get('hourslot_encoder', float('nan')):.1%} / "
                     f"{sh.get('rest_residual', float('nan')):.1%} | {r['history_path_heads']['median_s']:.4f} |")
        L.append("\nThe isolated history+heads time is launch-bound and overlaps the hour encoder's GPU work inside a "
                 "full step, so it is larger than the residual.")
        L.append("")
    L += ["## 2. Training step (fwd+bwd+clip+AdamW, batch 4, random inputs)", "",
          "| model | impl | params | median s/step | p10 | p90 | peak GiB |", "|---|---|---|---|---|---|---|"]
    for r in R["train_step"]:
        L.append(f"| {r['model']} | {r['impl']} | {r['params']:,} | {r['median_s']:.4f} | {r['p10_s']:.4f} | "
                 f"{r['p90_s']:.4f} | {r['peak_mem_gib']:.2f} |")
    dc = R.get("data_cost") or {}
    if "median_s" in dc:
        L.append(f"\nTrainer CPU data cost per step (decline make_batch + normalizer, bs 4): {dc['median_s']:.4f} s "
                 "(included in the trainers' s/step).")
    L += ["", "## 3. Deployment inference (forward_slot, batch 1: 3 today hours + 90 stored slot embeddings)", "",
          "Eager PyTorch (no CUDA graph / torch.compile: forward_slot has host syncs, so launch overhead is included). "
          "autocast = fp32 weights + bf16 autocast (weights re-cast each call); bf16 w = model.to(bfloat16).", "",
          "| model | params | GPU autocast fused ms | GPU autocast torch ms | GPU bf16 w fused ms | GPU bf16 w torch ms | "
          "GPU peak MiB (activ.) | CPU fp32 ms (threads) |",
          "|---|---|---|---|---|---|---|---|"]

    def ms(d, k):
        x = (d or {}).get(k) or {}
        return f"{x['median_s'] * 1e3:.2f}" if "median_s" in x else ("error" if "error" in x else "")

    for n, r in R["deploy"].items():
        g, gw = r["gpu_bf16"], r.get("gpu_bf16_weights") or {}
        fk = "triton_fused" if "triton_fused" in g else "n/a"
        f = g[fk]
        L.append(f"| {n} | {r['params']:,} | {ms(g, fk)} | {ms(g, 'torch')} | {ms(gw, fk)} | {ms(gw, 'torch')} | "
                 f"{f['peak_mem_mib']:.0f} ({f['peak_activation_mib']:.1f}) | {r['cpu_fp32']['median_s'] * 1e3:.1f} "
                 f"({r['cpu_fp32']['threads']}) |")
    if R.get("kernel_check"):
        L += ["", "## 4. SAC kernel check on trained checkpoints (decline test eval batches)", "",
              "| ckpt | n | max dlogit fused-torch(bf16) | fused-fp32 | torch bf16-fp32 | max dscore fused-fp32 | "
              "check (fused-fp32 <= 2x bf16-fp32 + 1e-3) | fwd b4 fused ms | torch ms | speedup |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in R["kernel_check"]:
            if "skipped" in r:
                L.append(f"| {r['tag']} | skipped: {r['skipped']} |"); continue
            s = r["forward_replay_b4"]
            L.append(f"| {r['tag']} | {r['n']} | {r['max_d_logit_fused_vs_torch_bf16']:.2e} | "
                     f"{r['max_d_logit_fused_vs_torch_fp32']:.2e} | {r['max_d_logit_torch_bf16_vs_fp32']:.2e} | "
                     f"{r['max_d_score_fused_vs_torch_fp32']:.2e} | {'PASS' if r.get('pass') else 'FAIL'} | "
                     f"{s['triton_fused']['median_s'] * 1e3:.2f} | "
                     f"{s['torch']['median_s'] * 1e3:.2f} | {r['fused_speedup']:.2f}x |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cpu-iters", type=int, default=50)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--skip-444m", action="store_true")
    ap.add_argument("--families", default="sisa v7", help="compact families to bench (amendment 2: sisa v7 tf mamba)")
    ap.add_argument("--sections", default="1,2,3,4")
    ap.add_argument("--ckpt", action="append", default=[], metavar="TAG=PATH", help="trained compact sisa checkpoint(s)")
    ap.add_argument("--kernel-batches", type=int, default=16)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args()
    factory.assert_clean_env()
    if args.iters < 50:
        print(f"[bench] NOTE: --iters {args.iters} < 50 (design minimum): quick check only", flush=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    secs = set(args.sections.split(","))
    free_b, total_b = torch.cuda.mem_get_info()
    R = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "iters": args.iters, "warmup": args.warmup,
         "cpu_iters": args.cpu_iters, "gpu_free_mib_at_start": free_b / 2**20, "gpu_total_mib": total_b / 2**20,
         "started": time.strftime("%F %T")}
    try:
        import sisa
        R["sisa_backends"] = sisa.backends.describe()
    except Exception as e:  # noqa: BLE001
        R["sisa_backends"] = f"{type(e).__name__}: {e}"
    specs = model_specs(args.skip_444m, tuple(args.families.split()))
    if "1" in secs and not args.skip_444m:
        R["profile_444m"] = {}
        for name, arch in specs[:2]:
            print(f"[bench 1] profile {name}", flush=True)
            R["profile_444m"][name] = profile_444m(name, arch, args.iters, args.warmup, dev)
    if "2" in secs:
        R["train_step"] = []
        for name, arch in specs:
            with torch.device("meta"):
                impls = impls_for(build_model(arch))
            for impl in impls:
                print(f"[bench 2] train step {name} [{impl}]", flush=True)
                r = train_step_bench(name, arch, impl, args.iters, args.warmup, dev)
                r["model"] = name
                R["train_step"].append(r)
        R["data_cost"] = data_cost(max(10, args.iters // 2))
    if "3" in secs:
        R["deploy"] = {}
        for name, arch in specs:
            print(f"[bench 3] deploy {name}", flush=True)
            R["deploy"][name] = deploy_bench(name, arch, args.iters, args.warmup, args.cpu_iters, dev, args.cpu_threads)
    if "4" in secs and args.ckpt:
        R["kernel_check"] = []
        for it in args.ckpt:
            tag, path = it.split("=", 1)
            print(f"[bench 4] kernel check {tag}", flush=True)
            R["kernel_check"].append(kernel_check(tag, path, dev, args.kernel_batches, args.iters, args.warmup))
    R["finished"] = time.strftime("%F %T")
    md = to_md(R) if "train_step" in R and "deploy" in R else json.dumps(R, indent=1, default=str)
    print(md, flush=True)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(R, f, indent=1, default=str)
    if args.md_out:
        with open(args.md_out, "w") as f:
            f.write(md + "\n")
    bad = [r["tag"] for r in R.get("kernel_check", []) if "skipped" not in r and not r.get("pass")]
    if bad:
        raise SystemExit(f"[bench 4] SAC kernel check FAILED for {bad} (fused deviates from fp32 beyond bf16 noise)")


if __name__ == "__main__":
    main()
