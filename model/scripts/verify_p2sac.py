"""Verify the SAC SISA history-path swap: checks V1-V9 of the paper-2 plan (GPU, about 1 minute).

Run in the p2sac container on GPU0 (see scripts/run_p2sac.sh, step S2):

    python scripts/verify_p2sac.py --expect-sha <host sha256 of sisa modeling+functional+config> \
        --json-out ./outputs/p2sac/results/verify_p2sac.json

V1 provenance   sisa.__file__ / __version__ / 3-file sha256 / RG_BACKBONE + SISA_REPO_PATH unset
V2 module types 18 x sisa.SISABlock(+SISAAttention); no HistoryEncoder/QueryRefiner/_MambaMHAFallback in the
                reader; hourslot still 10 _MambaMHAFallback blocks with gate_proj
V3 counts       reader 239,521,632 / layer 13,305,904 / model 444,681,929 / trainable replay set 384,366,694
V4 load         missing == the 311 history_reader.* keys; unexpected == 225 history_encoder.* + 123 query_refiner.*;
                adapter/hourslot/heads == v7 before the reset; after it heads differ, adapter/hourslot still equal
V5 SAC init     forget_b 4, alpha_b -5, W_C 0, RMSNorm 1, theta std in [.009,.011], lambda_raw -1 float32 on CUDA
V6 backend      describe(); select_impl('auto') under bf16 == triton_fused; torch vs triton_fused (both bf16) on one
                batch, twice: (1) the reset reader (W_C == 0, so the SSM term is exactly 0 in both backends: this
                pass only covers the content/forget path) and (2) W_C ~ N(0, .02) in every layer (restored after),
                which switches on the C/B rotation by Phi, the decay factorisation and lam; pass 2 first checks
                ssm/content > .05 in every layer. Forward: center_cls / anomaly_logit; backward: the reader grads
                compared per group (W_C, W_B, theta_proj, lambda_raw, alpha_proj, rest, all), so a mismatch in the
                small SSM tensors is not hidden by the large W_Q/K/V/O + FFN grads. A float32 torch run gives the
                bf16 noise floor: tolerance = max(fixed tol, 2 x noise)
V7 causality    torch path, fp32, eval: today does not touch history states; slot j reaches READ and leaves
                positions < j bit-identical; |d center / d slot_j| vs age; reversed days change center_cls
V8 masking      masked slot content ignored (bit-identical); all-missing -> read_idx 3 / 0, finite; identity packing
V9 flow         logit(real) != logit(zeroed) / logit(other) at init; after one backward every reader parameter has a
                finite grad and W_C.grad != 0 in every layer

--selftest-cpu dry-runs the device-independent subset on CPU: V1, V2/V3 and V4 key sets on the meta device,
V5/V7/V8/V9 on a tiny reader / tiny model, and the V6 code path with torch vs torch (no GPU, a few seconds).

--parity-ckpt PATH (repeatable; plan risk 12) instead checks trained sisa_sac checkpoints (W_C != 0), forward only:
triton_fused vs torch (both bf16) on the first --parity-batches decline eval batches (default_rng(9999)), with
torch float32 as the noise floor and as the deployment reference (Jetson / CPU run the torch path). Reports the
per-layer ssm/content of each checkpoint and the deployment gap (fused bf16 vs torch fp32) of the anomaly score:

    python scripts/verify_p2sac.py --parity-ckpt <ckpt.pt> [--parity-ckpt ...] --json-out <parity.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import ft_common as ftc  # noqa: E402
from src.models import factory  # noqa: E402
from src.models.factory import READER_PRESETS, build_model, check_v7_load, load_state  # noqa: E402
from src.models.tiers.history_reader import _import_sisa, sisa_provenance  # noqa: E402

V7 = "./data/stage5_full_v7.pt"
POOL = "./data/synth_routine/real_state_pools.npz"
NORM = "/data/ckpt/normalizer.pkl"
EXPECT = dict(reader=239_521_632, layer=13_305_904, total=444_681_929, replay_trainable=384_366_694,
              n_layer=18, missing=311, unexpected_he=225, unexpected_qr=123)
DO = np.repeat(np.arange(30, dtype=np.int64), 3)
SP = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DT = ((0 - (30 - DO)) % 7).astype(np.int64)


class Checks:
    def __init__(self):
        self.rows = []

    def __call__(self, vid: str, name: str, cond, detail="") -> bool:
        ok = bool(cond)
        self.rows.append({"id": vid, "name": name, "ok": ok, "detail": detail})
        print(f"[{vid}] {'PASS' if ok else 'FAIL'} {name}{(' -- ' + str(detail)) if detail != '' else ''}", flush=True)
        return ok

    def info(self, vid: str, name: str, detail, quiet: bool = False):
        self.rows.append({"id": vid, "name": name, "ok": None, "detail": detail})
        if not quiet:                                   # quiet: --json-out only
            print(f"[{vid}] info {name}: {detail}", flush=True)

    def guard(self, vid: str, name: str, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - report and continue with the other checks
            self(vid, name, False, f"{type(e).__name__}: {e}")
            return None

    @property
    def ok(self):
        return all(r["ok"] is not False for r in self.rows)


# ---------------------------------------------------------------------------------------------- V1
def v1_provenance(C, expect_file=None, expect_sha=None):
    sisa = _import_sisa()
    prov = sisa_provenance(sisa)
    C.info("V1", "sisa provenance", prov)
    if expect_file:
        C("V1", "sisa.__file__", prov["file"] == expect_file, prov["file"])
    C("V1", "sisa.__version__ == 0.1.0", prov["version"] == "0.1.0", prov["version"])
    if expect_sha:
        C("V1", "3-file sha256 == host pre-flight hash", prov["sha256"] == expect_sha, prov["sha256"])
    else:
        C.info("V1", "3-file sha256 (no --expect-sha given)", prov["sha256"])
    for k in factory.FORBIDDEN_ENV:
        C("V1", f"{k} unset", not os.environ.get(k), os.environ.get(k, ""))
    return sisa, prov


# ---------------------------------------------------------------------------------------------- V2 / V3
def v2_types(C, model, sisa, expect_layers=EXPECT["n_layer"]):
    from src.models.sisa_block import _MambaMHAFallback
    from src.models.tiers import HistoryEncoder, QueryRefiner

    rd = model.history_reader
    C("V2", f"reader has {expect_layers} layers", len(rd.layers) == expect_layers, len(rd.layers))
    C("V2", "every layer is sisa.SISABlock with sisa.SISAAttention",
      all(type(l) is sisa.SISABlock and type(l.attn) is sisa.SISAAttention for l in rd.layers))
    bad = [type(m).__name__ for m in rd.modules() if isinstance(m, (HistoryEncoder, QueryRefiner, _MambaMHAFallback))]
    C("V2", "no HistoryEncoder/QueryRefiner/_MambaMHAFallback under history_reader", not bad, bad[:3])
    C("V2", "model has no history_encoder / query_refiner",
      not hasattr(model, "history_encoder") and not hasattr(model, "query_refiner"))
    hs = model.hourslot_encoder.blocks
    C("V2", "hourslot_encoder: 10 _MambaMHAFallback blocks with gate_proj",
      len(hs) == 10 and all(type(b.block) is _MambaMHAFallback and hasattr(b.block, "gate_proj") for b in hs),
      f"{len(hs)} blocks")


def v3_counts(C, model):
    pr = ftc.param_report(model)
    C("V3", "reader params 239,521,632", pr["by_module"]["history_reader"] == EXPECT["reader"],
      f"{pr['by_module']['history_reader']:,}")
    C("V3", "per layer 13,305,904", pr["reader_per_layer"] == EXPECT["layer"], f"{pr['reader_per_layer']:,}")
    C("V3", "model total 444,681,929", pr["total"] == EXPECT["total"], f"{pr['total']:,}")
    C("V3", "trainable replay set 384,366,694", pr["replay_path_trainable"] == EXPECT["replay_trainable"],
      f"{pr['replay_path_trainable']:,}")
    return pr


# ---------------------------------------------------------------------------------------------- V4
def v4_load(C, model, state, reinit_fn, compare_tensors=True):
    missing, unexpected = model.load_state_dict(state, strict=False)
    rep = C.guard("V4", "check_v7_load key-set assertion", lambda: check_v7_load(model, state.keys(), missing, unexpected))
    if rep is None:
        return None
    C("V4", "missing == 311 history_reader.* keys", rep["n_missing"] == EXPECT["missing"]
      and rep["missing_by_prefix"]["history_reader"] == EXPECT["missing"], rep["n_missing"])
    C("V4", "unexpected == 225 history_encoder.* + 123 query_refiner.*",
      rep["unexpected_by_prefix"] == {"history_encoder": EXPECT["unexpected_he"], "query_refiner": EXPECT["unexpected_qr"]}
      and rep["n_unexpected"] == EXPECT["unexpected_he"] + EXPECT["unexpected_qr"], rep["unexpected_by_prefix"])
    if not compare_tensors:
        return rep
    keep = ("feature_adapter.", "hourslot_encoder.")
    sd = model.state_dict()

    def equal_prefix(prefixes):
        bad = [k for k in sd if k.startswith(prefixes) and not torch.equal(sd[k], state[k].to(sd[k].device))]
        return bad

    C("V4", "before reset: adapter/hourslot/heads == v7", not equal_prefix(keep + ("heads.",)), equal_prefix(keep + ("heads.",))[:3])
    model.history_reader.reset_parameters()
    ftc.safe_reinit(model.heads, reinit_fn)
    sd = model.state_dict()
    heads_same = [k for k in sd if k.startswith("heads.") and k.endswith("weight") and torch.equal(sd[k], state[k].to(sd[k].device))]
    C("V4", "after reset: heads differ from v7", not heads_same, heads_same[:3])
    C("V4", "after reset: adapter/hourslot still == v7", not equal_prefix(keep), equal_prefix(keep)[:3])
    return rep


# ---------------------------------------------------------------------------------------------- V5
def v5_init(C, reader, device):
    ats = [l.attn for l in reader.layers]
    C("V5", "forget_proj.bias == 4", all(torch.all(a.forget_proj.bias == 4.0) for a in ats))
    C("V5", "alpha_proj.bias == -5", all(torch.all(a.alpha_proj.bias == -5.0) for a in ats))
    C("V5", "W_C == 0", all(torch.all(a.W_C.weight == 0) for a in ats))
    norms = [m for m in reader.modules() if type(m).__name__ == "RMSNorm"]
    C("V5", "all RMSNorm weights == 1", all(torch.all(m.weight == 1.0) for m in norms), f"{len(norms)} norms")
    stds = [float(a.theta_proj.weight.detach().float().std()) for a in ats]
    C("V5", "theta_proj std in [0.009, 0.011]", all(0.009 <= s <= 0.011 for s in stds), f"{min(stds):.5f}..{max(stds):.5f}")
    C("V5", f"lambda_raw == -1 and float32 on {torch.device(device).type}",
      all(torch.all(a.lambda_raw == -1.0) and a.lambda_raw.dtype == torch.float32 and a.lambda_raw.device.type == torch.device(device).type
          for a in ats))


# ---------------------------------------------------------------------------------------------- batch helpers
def decline_batch(device, normalizer_path=NORM, pool=POOL):
    """One eval batch of the decline task (eval persons, default_rng(9999)), as forward_replay kwargs."""
    from personal_finetune_decline import make_batch, to_kw
    from src.data.normalization import FeatureNormalizer

    R = np.load(pool)["X_all"].astype(np.float32); R = R[~np.isnan(R).any(axis=1)]
    H, T, y, kind = make_batch(R, np.arange(4000, 5000), np.random.default_rng(9999), 4)
    kw = ftc.replay_kw_from_batch(H, T, FeatureNormalizer.load(normalizer_path), device, to_kw)
    return kw, torch.from_numpy(y).float().to(device)


def random_replay_batch(device, B=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    kw = dict(history_features_norm=torch.randn(B, 90, 60, 12, generator=g), today_features_norm=torch.randn(B, 3, 60, 12, generator=g),
              day_offset=torch.from_numpy(np.tile(DO, (B, 1))), slot_pos=torch.from_numpy(np.tile(SP, (B, 1))),
              day_type=torch.from_numpy(np.tile(DT, (B, 1))), history_mask=torch.ones(B, 90), today_mask=torch.ones(B, 3, 60))
    return {k: v.to(device) for k, v in kw.items()}, torch.tensor([0.0, 1.0, 1.0, 0.0][:B], device=device)


def _autocast(device, enabled=True):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(enabled) and torch.device(device).type == "cuda")


class _FrozenEncoders:
    """Temporarily freeze adapter + hourslot so the 93 hourslot passes build no graph (reader checks only)."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.saved = [(p, p.requires_grad) for m in (self.model.feature_adapter, self.model.hourslot_encoder)
                      for p in m.parameters()]
        for p, _ in self.saved:
            p.requires_grad_(False)

    def __exit__(self, *a):
        for p, r in self.saved:
            p.requires_grad_(r)


def reader_grads(model, kw, y, autocast=True):
    model.zero_grad(set_to_none=True)
    with _FrozenEncoders(model), _autocast(next(model.parameters()).device, autocast):
        out = model.forward_replay(**kw)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out["anomaly_logit"].squeeze(-1), y)
    loss.backward()
    g = {n: (None if p.grad is None else p.grad.detach().float().clone()) for n, p in model.history_reader.named_parameters()}
    model.zero_grad(set_to_none=True)
    return out, g


# ---------------------------------------------------------------------------------------------- V6
# Reader parameters that only act through the SSM term lam*exp(g_i-g_j)*(C~_i.B~_j) (+ W_C itself); "rest" is
# W_Q/K/V/O, forget_proj, the FFN, the norms and the embeddings. Patterns match "layers.<i>.attn.<name>...".
SSM_GROUPS = (("W_C", ".attn.W_C."), ("W_B", ".attn.W_B."), ("theta_proj", ".attn.theta_proj."),
              ("lambda_raw", ".attn.lambda_raw"), ("alpha_proj", ".attn.alpha_proj."))
SSM_ONLY = ("W_B", "theta_proj", "lambda_raw", "alpha_proj")   # grads exactly 0 while W_C == 0
V6_TOL = dict(rel_center=1e-2, d_logit=2e-2, cos=0.99)
V6_WC_STD = 0.02
V6_MIN_SSM_RATIO = 0.05


def _grad_groups(names):
    groups = {g: [n for n in names if pat in n] for g, pat in SSM_GROUPS}
    used = {n for ns in groups.values() for n in ns}
    groups["rest"] = [n for n in names if n not in used]
    groups["all"] = list(names)
    return {g: ns for g, ns in groups.items() if ns}


def _cos(a, b):
    if float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
        return None
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _rel(a, ref):
    return float((a.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))


def _impl_run(model, kw, y, impl, autocast=True):
    rd = model.history_reader
    saved = rd.attn_impl
    try:
        rd.set_attn_impl(impl)
        out, g = reader_grads(model, kw, y, autocast=autocast)
    finally:
        rd.set_attn_impl(saved)
    return out["center_cls"].detach().float(), out["anomaly_logit"].detach().float(), g


def _cos_tol(cos_noise):
    """0.99, or looser only if bf16 itself already moves the grads that much (cos(torch bf16, torch fp32))."""
    return V6_TOL["cos"] if cos_noise is None else min(V6_TOL["cos"], 1.0 - 2.0 * (1.0 - cos_noise))


def _parity_pass(C, model, kw, y, impls, label, expect_zero=()):
    """impls[1] vs impls[0], both under bf16 autocast (CUDA), + impls[0] in float32 as the bf16 noise floor."""
    ra, rb = impls
    ca, la, ga = _impl_run(model, kw, y, ra)
    cb, lb, gb = _impl_run(model, kw, y, rb)
    c32, l32, g32 = _impl_run(model, kw, y, ra, autocast=False)
    rel, rel_n = _rel(cb, ca), _rel(ca, c32)
    dl, dl_n = float((lb - la).abs().max()), float((la - l32).abs().max())
    t_rel, t_dl = max(V6_TOL["rel_center"], 2 * rel_n), max(V6_TOL["d_logit"], 2 * dl_n)
    C("V6", f"[{label}] {ra} vs {rb}: rel err center_cls < {t_rel:.1e}", rel < t_rel,
      f"{rel:.2e} (bf16 noise floor {ra} bf16 vs fp32: {rel_n:.2e})")
    C("V6", f"[{label}] {ra} vs {rb}: max|d anomaly_logit| < {t_dl:.1e}", dl < t_dl, f"{dl:.2e} (noise {dl_n:.2e})")
    names = [n for n in ga if ga[n] is not None and gb.get(n) is not None and g32.get(n) is not None]
    C("V6", f"[{label}] both backends give a grad for every reader parameter",
      len(names) == len(ga) == len(gb), f"{len(names)}/{len(ga)}")
    rows = {}
    groups = _grad_groups(names)
    g_all = float(torch.cat([ga[n].flatten() for n in groups["all"]]).norm()) if names else 0.0
    for gname, ns in groups.items():
        va, vb, v32 = (torch.cat([g[n].flatten() for n in ns]) for g in (ga, gb, g32))
        na, nb = float(va.norm()), float(vb.norm())
        cos, cos_n = _cos(va, vb), _cos(va, v32)
        row = {"n_tensors": len(ns), "numel": int(va.numel()), "impls": [ra, rb], "norm_ref": na, "norm_other": nb,
               "cos": cos, "cos_noise_fp32": cos_n, "rel": (float((vb - va).norm()) / na) if na > 0 else None}
        rows[gname] = row
        if gname in expect_zero:                     # c~ = 0 => these only see 0 * (...); expected exactly 0
            C("V6", f"[{label}] grad {gname}: 0 in both backends (W_C == 0; <= 1e-7 x |all grads|)",
              na <= 1e-7 * g_all and nb <= 1e-7 * g_all, f"|g| {ra}={na:.2e} {rb}={nb:.2e} (|all|={g_all:.2e})")
            continue
        tol = _cos_tol(cos_n)
        C("V6", f"[{label}] grad {gname}: non-zero in both, cos({ra}, {rb}) > {tol:.4f}",
          na > 0 and nb > 0 and cos is not None and cos > tol,
          f"cos={cos if cos is None else round(cos, 6)} (noise {cos_n if cos_n is None else round(cos_n, 6)}) "
          f"over {len(ns)} tensors, |g| {ra}={na:.2e} {rb}={nb:.2e}")
    return {"rel_center": rel, "rel_center_noise": rel_n, "d_logit": dl, "d_logit_noise": dl_n, "grads": rows}


def v6_backend(C, model, kw, y, device, impls=("torch", "triton_fused"), wc_std=V6_WC_STD, seed=1234):
    """Two parity passes (see the module docstring). ``impls=("torch", "torch")`` is the CPU dry run."""
    rd = model.history_reader
    if "triton_fused" in impls:
        import sisa

        C.info("V6", "sisa.backends.describe()", sisa.backends.describe())
        x = torch.zeros(1, 8, rd.cfg.d_model, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sel = sisa.backends.select_impl("auto", x, rd.cfg)
        C("V6", "select_impl('auto') under bf16 autocast == triton_fused", sel == "triton_fused", sel)
    out = {"init": _parity_pass(C, model, kw, y, impls, "init W_C=0", expect_zero=SSM_ONLY)}
    label = f"W_C~N(0,{wc_std})"
    saved = [layer.attn.W_C.weight.detach().clone() for layer in rd.layers]
    gen = torch.Generator().manual_seed(seed)
    try:
        with torch.no_grad():
            for layer in rd.layers:
                w = layer.attn.W_C.weight
                w.copy_((torch.randn(w.shape, generator=gen) * wc_std).to(device=w.device, dtype=w.dtype))
        diag = ftc.sac_diag(model, kw)
        ratios = [r["ssm_over_content"] for r in diag]
        ok = all(math.isfinite(r) for r in ratios) and min(ratios) > V6_MIN_SSM_RATIO
        C("V6", f"[{label}] SSM term switched on in every layer: min ssm/content > {V6_MIN_SSM_RATIO}", ok,
          f"min {min(ratios):.3f} max {max(ratios):.3f}")
        out["wc_on"] = _parity_pass(C, model, kw, y, impls, label)
        out["wc_on"]["ssm_over_content"] = ratios
    finally:
        with torch.no_grad():
            for layer, w0 in zip(rd.layers, saved):
                layer.attn.W_C.weight.copy_(w0)
    C("V6", "W_C restored to the SAC init (== 0) after the parity passes",
      all(torch.equal(layer.attn.W_C.weight, w0) for layer, w0 in zip(rd.layers, saved))
      and all(torch.all(w0 == 0) for w0 in saved))
    C.info("V6", "parity numbers (per grad group: cos, norms, rel, fp32 noise floor)", out, quiet=True)
    return out


# ---------------------------------------------------------------------------------------------- trained-checkpoint parity
def decline_batches(device, n, normalizer_path=NORM, pool=POOL):
    """The first ``n`` decline eval batches (eval persons 4000..4999, default_rng(9999), batch 4)."""
    from personal_finetune_decline import make_batch, to_kw
    from src.data.normalization import FeatureNormalizer

    R = np.load(pool)["X_all"].astype(np.float32); R = R[~np.isnan(R).any(axis=1)]
    norm = FeatureNormalizer.load(normalizer_path)
    rng = np.random.default_rng(9999)
    out = []
    for _ in range(n):
        H, T, y, _ = make_batch(R, np.arange(4000, 5000), rng, 4)
        out.append((ftc.replay_kw_from_batch(H, T, norm, device, to_kw), torch.from_numpy(y).float().to(device)))
    return out


@torch.no_grad()
def _forward_outputs(model, batches, impl, autocast):
    rd = model.history_reader
    saved = rd.attn_impl
    cs, ls, ss = [], [], []
    try:
        rd.set_attn_impl(impl)
        for kw, _ in batches:
            with _autocast(kw["history_features_norm"].device, autocast):
                o = model.forward_replay(**kw)
            cs.append(o["center_cls"].float()); ls.append(o["anomaly_logit"].float()); ss.append(o["anomaly_score"].float())
    finally:
        rd.set_attn_impl(saved)
    return torch.cat(cs), torch.cat(ls), torch.cat(ss)


def parity_ckpts(C, paths, device, batches, impls=("torch", "triton_fused"), builder=build_model):
    """Plan risk 12 (deployment, not a gate): forward parity on trained sisa_sac checkpoints, where W_C != 0."""
    ra, rb = impls
    results = []
    for path in paths:
        tag = os.path.basename(path)
        model, info = factory.load_for_eval(path, device, attn_impl="auto", builder=builder)
        if info["arch"]["history_path"] != "sisa_sac":
            C.info("P", f"{tag}: not a sisa_sac checkpoint, skipped", info["arch"])
            del model
            continue
        diag = ftc.sac_diag(model, batches[0][0])
        ratios = [r["ssm_over_content"] for r in diag]
        ca, la, sa = _forward_outputs(model, batches, ra, True)
        cb, lb, sb = _forward_outputs(model, batches, rb, True)
        c32, l32, s32 = _forward_outputs(model, batches, ra, False)
        rel, rel_n = _rel(cb, ca), _rel(ca, c32)
        dl, dl_n = float((lb - la).abs().max()), float((la - l32).abs().max())
        t_rel, t_dl = max(V6_TOL["rel_center"], 2 * rel_n), max(V6_TOL["d_logit"], 2 * dl_n)
        n = int(la.numel())
        C("P", f"{tag}: {ra} vs {rb} (bf16) rel err center_cls < {t_rel:.1e}", rel < t_rel,
          f"{rel:.2e} (noise floor {ra} bf16 vs fp32 {rel_n:.2e}; n={n})")
        C("P", f"{tag}: {ra} vs {rb} (bf16) max|d anomaly_logit| < {t_dl:.1e}", dl < t_dl, f"{dl:.2e} (noise {dl_n:.2e})")
        gap = {"rel_center": _rel(cb, c32), "max_d_logit": float((lb - l32).abs().max()),
               "max_d_score": float((sb - s32).abs().max()), "mean_d_score": float((sb - s32).abs().mean())}
        C.info("P", f"{tag}: deployment gap {rb} bf16 vs {ra} fp32", gap)
        C.info("P", f"{tag}: ssm/content per layer (trained W_C)",
               {"min": min(ratios), "max": max(ratios), "per_layer": [round(r, 4) for r in ratios]})
        results.append({"ckpt": os.path.abspath(path), "tag": tag, "n": n, "impls": list(impls),
                        "rel_center": rel, "rel_center_noise": rel_n, "d_logit": dl, "d_logit_noise": dl_n,
                        "ok": rel < t_rel and dl < t_dl, "deployment_gap": gap, "ssm_over_content": ratios,
                        "attn_impl_resolved": info.get("attn_impl_resolved")})
        del model
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------------------------- V7 / V8 (reader level)
def _reader_inputs(d, device, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = dict(hist=torch.randn(B, 90, d, generator=g), slot_pos=torch.from_numpy(np.tile(SP, (B, 1))),
             day_type=torch.from_numpy(np.tile(DT, (B, 1))), hist_mask=torch.ones(B, 90),
             today=torch.randn(B, 3, d, generator=g), today_valid=torch.ones(B, 3, dtype=torch.bool),
             day_offset=torch.from_numpy(np.tile(DO, (B, 1))))
    return {k: v.to(device) for k, v in t.items()}


def _maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def v7_causality(C, reader, device):
    saved, was_training = reader.attn_impl, reader.training
    reader.set_attn_impl("torch"); reader.eval()
    d = reader.cfg.d_model
    try:
        a = _reader_inputs(d, device)
        B = a["hist"].shape[0]
        with torch.no_grad():
            ca, xa, _, _ = reader(**a, return_hidden=True)
            cb, xb, _, _ = reader(**dict(a, today=a["today"] + torch.randn_like(a["today"])), return_hidden=True)
            C("V7", "(a) perturbing today leaves history states 0..89 bit-identical", torch.equal(xa[:, :90], xb[:, :90]),
              f"max|d|={_maxdiff(xa[:, :90], xb[:, :90]):.1e}")
            C("V7", "(a) ... and changes center_cls", not torch.equal(ca, cb), f"max|d|={_maxdiff(ca, cb):.2e}")
            for j in (0, 44, 89):
                hist = a["hist"].clone(); hist[:, j] += torch.randn_like(hist[:, j])
                cj, xj, _, _ = reader(**dict(a, hist=hist), return_hidden=True)
                C("V7", f"(b) slot {j} changes center_cls", not torch.equal(ca, cj), f"max|d|={_maxdiff(ca, cj):.2e}")
                if j > 0:
                    C("V7", f"(b) slot {j}: positions < {j} bit-identical", torch.equal(xa[:, :j], xj[:, :j]),
                      f"max|d|={_maxdiff(xa[:, :j], xj[:, :j]):.1e}")
            rev = lambda t: t.reshape(B, 30, 3, *t.shape[2:]).flip(1).reshape(t.shape)
            cr = reader(**dict(a, hist=rev(a["hist"]), day_type=rev(a["day_type"]), slot_pos=rev(a["slot_pos"]), day_offset=None))
            C("V7", "(c) reversing the history days changes center_cls", not torch.allclose(ca, cr, atol=1e-5),
              f"max|d|={_maxdiff(ca, cr):.2e}")
        hist = a["hist"].clone().requires_grad_(True)
        reader(**dict(a, hist=hist)).sum().backward()
        gn = hist.grad.norm(dim=-1).mean(0)                                     # [90] per slot
        ratio = float(gn[0] / gn[89].clamp_min(1e-30))
        C.info("V7", "|d center / d slot_j| oldest/newest (init: about e^-1.7 = 0.18 expected)",
               {"slot0": float(gn[0]), "slot44": float(gn[44]), "slot89": float(gn[89]), "ratio_0_89": ratio,
                "log_ratio": math.log(ratio) if ratio > 0 else None})
    finally:
        reader.set_attn_impl(saved); reader.train(was_training)


def v8_masking(C, reader, device):
    saved, was_training = reader.attn_impl, reader.training
    reader.set_attn_impl("torch"); reader.eval()
    d = reader.cfg.d_model
    try:
        a = _reader_inputs(d, device)
        B = a["hist"].shape[0]
        with torch.no_grad():
            ok, worst = True, 0.0
            for j in (0, 45, 89):
                m = a["hist_mask"].clone(); m[:, j] = 0
                h2 = a["hist"].clone(); h2[:, j] = 100.0 * torch.randn_like(h2[:, j])
                c1 = reader(**dict(a, hist_mask=m)); c2 = reader(**dict(a, hist=h2, hist_mask=m))
                ok &= torch.equal(c1, c2); worst = max(worst, _maxdiff(c1, c2))
            C("V8", "masked slot content leaves center_cls bit-identical", ok, f"max|d|={worst:.1e}")
            c, _, order, ridx = reader(**dict(a, hist_mask=torch.zeros_like(a["hist_mask"])), return_hidden=True)
            C("V8", "all-missing history: read_idx == 3, finite", bool(torch.all(ridx == 3)) and bool(torch.isfinite(c).all()),
              ridx.tolist())
            c0, _, _, r0 = reader(**dict(a, hist_mask=torch.zeros_like(a["hist_mask"]),
                                         today_valid=torch.zeros_like(a["today_valid"])), return_hidden=True)
            C("V8", "all-missing history + today: read_idx == 0, finite", bool(torch.all(r0 == 0)) and bool(torch.isfinite(c0).all()),
              r0.tolist())
            _, _, o1, r1 = reader(**a, return_hidden=True)
            C("V8", "training masks (all ones): packing is the identity",
              torch.equal(o1, torch.arange(94, device=o1.device).expand(B, -1)) and bool(torch.all(r1 == 93)))
    finally:
        reader.set_attn_impl(saved); reader.train(was_training)


# ---------------------------------------------------------------------------------------------- V9
def v9_flow(C, model, kw, y):
    model.eval()
    with torch.no_grad(), _autocast(kw["history_features_norm"].device):
        lr = model.forward_replay(**kw)["anomaly_logit"].float()
        lz = model.forward_replay(**dict(kw, history_features_norm=torch.zeros_like(kw["history_features_norm"])))["anomaly_logit"].float()
        lo = model.forward_replay(**dict(kw, history_features_norm=torch.roll(kw["history_features_norm"], 1, 0)))["anomaly_logit"].float()
    dz, do = float((lr - lz).abs().max()), float((lr - lo).abs().max())
    C("V9", "history reaches the score: max|logit(real) - logit(zeroed)| > 0", dz > 0, f"{dz:.3e}")
    C("V9", "history reaches the score: max|logit(real) - logit(other)| > 0", do > 0, f"{do:.3e}")
    _, g = reader_grads(model, kw, y)
    none = [n for n, t in g.items() if t is None]
    nonfin = [n for n, t in g.items() if t is not None and not torch.isfinite(t).all()]
    C("V9", "every reader parameter has a finite, non-None grad", not none and not nonfin, (none + nonfin)[:4])
    wc = [float(g[f"layers.{i}.attn.W_C.weight"].abs().sum()) for i in range(len(model.history_reader.layers))]
    C("V9", "W_C.grad != 0 in every layer", all(v > 0 for v in wc), f"min |W_C.grad|_1 = {min(wc):.3e}")


# ---------------------------------------------------------------------------------------------- runs
def run_gpu(args, C):
    from personal_finetune_decline import reinit

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("verify_p2sac.py needs CUDA (use --selftest-cpu for the CPU subset)")
    sisa, prov = v1_provenance(C, args.expect_sisa_file, args.expect_sha)
    sisa.set_check_mode("sync")
    ftc.seed_all(0)
    model = build_model({"history_path": "sisa_sac", "reader": dict(READER_PRESETS["A"], attn_impl="auto")}).to(device)
    v2_types(C, model, sisa)
    v3_counts(C, model)
    _, state = load_state(args.ckpt)
    v4_load(C, model, state, reinit)
    del state
    v5_init(C, model.history_reader, device)
    kw, y = decline_batch(device, args.normalizer_path, args.pool)
    C.guard("V9", "v9", lambda: v9_flow(C, model, kw, y))
    C.guard("V6", "v6", lambda: v6_backend(C, model, kw, y, device))
    C.guard("V7", "v7", lambda: v7_causality(C, model.history_reader, device))
    C.guard("V8", "v8", lambda: v8_masking(C, model.history_reader, device))
    C.info("mem", "max_memory_allocated GiB", torch.cuda.max_memory_allocated(device) / 2**30)


def run_selftest_cpu(args, C):
    """CPU dry run of the script logic: meta model for V2/V3/V4 key sets, tiny modules for V5/V7/V8/V9."""
    from personal_finetune_decline import reinit
    from src.models.feature_adapter import FeatureMinuteAdapter
    from src.models.full_model import SISARoutineGuard
    from src.models.tiers import HourSlotEncoder, MinuteEncoder, PatchEncoder
    from src.models.vitalguard import VitalGuard

    sisa, prov = v1_provenance(C, args.expect_sisa_file, args.expect_sha)
    with torch.device("meta"):
        meta = build_model({"history_path": "sisa_sac", "reader": dict(READER_PRESETS["A"], attn_impl="auto")})
    v2_types(C, meta, sisa)
    v3_counts(C, meta)
    if os.path.exists(args.ckpt):
        _, state = load_state(args.ckpt, mmap=True)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # meta copy is a no-op; only key sets are checked
            v4_load(C, meta, state, reinit, compare_tensors=False)
    del meta
    torch.manual_seed(0)
    tiny = SISARoutineGuard(patch_encoder=PatchEncoder(), minute_encoder=MinuteEncoder(in_dim=256, hidden_dim=64, n_blocks=1, n_heads=2),
                            feature_adapter=FeatureMinuteAdapter(12, 32, 48), hourslot_encoder=HourSlotEncoder(48, 128, 1, 2),
                            vitalguard=VitalGuard(hidden_dim=32, n_blocks=1, n_heads=2), history_path="sisa_sac",
                            reader_cfg=dict(d_model=128, n_layer=2, n_head=2, d_ff=256, d_state=32, attn_impl="auto"))
    v5_init(C, tiny.history_reader, "cpu")
    v7_causality(C, tiny.history_reader, "cpu")
    v8_masking(C, tiny.history_reader, "cpu")
    kw, y = random_replay_batch("cpu")
    wc_layers = len(tiny.history_reader.layers)
    assert wc_layers == 2
    v9_flow(C, tiny, kw, y)
    v6_backend(C, tiny, kw, y, "cpu", impls=("torch", "torch"))     # code path only (no Triton on CPU)


def run_parity(args, C):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("--parity-ckpt needs CUDA (triton_fused)")
    sisa, _ = v1_provenance(C, args.expect_sisa_file, args.expect_sha)
    sisa.set_check_mode("sync")
    batches = decline_batches(device, args.parity_batches, args.normalizer_path, args.pool)
    return parity_ckpts(C, args.parity_ckpt, device, batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=V7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool", default=POOL)
    ap.add_argument("--normalizer-path", default=NORM)
    ap.add_argument("--expect-sha", default=None, help="sha256 of cat modeling.py functional.py config.py (host)")
    ap.add_argument("--expect-sisa-file", default="/ext/sisa-sac/src/sisa/__init__.py")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--selftest-cpu", action="store_true")
    ap.add_argument("--parity-ckpt", action="append", default=None, metavar="PATH",
                    help="plan risk 12: torch vs triton_fused forward parity on trained sisa_sac checkpoints "
                         "(repeatable; replaces the V1-V9 run)")
    ap.add_argument("--parity-batches", type=int, default=8)
    args = ap.parse_args()
    if args.parity_ckpt and args.selftest_cpu:
        raise SystemExit("--parity-ckpt and --selftest-cpu are separate modes")
    t0 = time.time()
    C = Checks()
    parity = None
    if args.parity_ckpt:
        parity = run_parity(args, C)
    else:
        (run_selftest_cpu if args.selftest_cpu else run_gpu)(args, C)
    n_fail = sum(1 for r in C.rows if r["ok"] is False)
    n_pass = sum(1 for r in C.rows if r["ok"] is True)
    mode = " [selftest-cpu]" if args.selftest_cpu else (" [parity-ckpt]" if args.parity_ckpt else "")
    print(f"verify_p2sac: {n_pass} passed, {n_fail} failed ({time.time() - t0:.1f}s){mode}", flush=True)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        payload = {"ok": C.ok, "selftest_cpu": args.selftest_cpu, "checks": C.rows, "wall_s": time.time() - t0}
        if parity is not None:
            payload["parity"] = parity
        with open(args.json_out, "w") as f:
            json.dump(ftc._jsonable(payload), f, indent=1, default=str)
    sys.exit(0 if C.ok else 1)


if __name__ == "__main__":
    main()
