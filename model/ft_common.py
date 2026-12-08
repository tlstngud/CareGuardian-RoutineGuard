"""Shared helpers for personal_finetune{,2,_decline}.py (paper-2: SAC SISA history path vs v7).

The training recipe stays literally inside each trainer:
  AdamW(model.parameters(), lr, weight_decay=0.01) (one group) / warmup max(50, total//20) + cosine to 0 /
  batch 4 / bf16 autocast, no GradScaler / clip_grad_norm_(..., 1.0) / BCEWithLogits on anomaly_logit /
  eval set from default_rng(9999) / train rng default_rng(seed+1) / report + save the LAST epoch.
This module only builds and loads the model (``setup_model``), seeds torch, checks the output
paths, and writes the summary JSON. Nothing here changes the default v7 behaviour except that
torch is now seeded (July never seeded torch, so seed 0 is not bit-identical to July).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

from src.models.compact import COMPACT_FAMILIES, COMPACT_PRESETS, FAMILY_HISTORY_PATH
from src.models.factory import (READER_PRESETS, assert_clean_env, build_model, is_compact, load_v7_init,
                                normalize_arch, resolve_attn_impl, resolve_attn_impls)

ATTN_IMPLS = ("auto", "torch", "triton", "triton_fused")
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TRACKED_FILES = ("ft_common.py", "src/models/full_model.py", "src/models/factory.py",
                 "src/models/tiers/history_reader.py", "src/models/compact.py",
                 "src/models/tiers/hour_sisa_encoder.py", "src/models/tiers/seq_baselines.py")
NOT_ON_REPLAY_PATH = ("patch_encoder", "minute_encoder", "vitalguard")   # unused by forward_replay
MODELS = ("v7_444m", "compact")
EVAL_SPLITS = ("test", "val")
EVAL_RNG_SEED = {"test": 9999, "val": 7777}          # test = the July eval rng; val = LR selection only


# ---------------------------------------------------------------------------------------------- CLI
def add_arch_args(ap):
    g = ap.add_argument_group("paper-2 history path (defaults = the July v7 recipe)")
    g.add_argument("--history-path", choices=("v7", "sisa_sac"), default="v7",
                   help="v7 = history_encoder+query_refiner (unchanged); sisa_sac = HistorySISAReader (official SAC)")
    g.add_argument("--reader-preset", choices=sorted(READER_PRESETS), default="A")
    g.add_argument("--attn-impl", choices=ATTN_IMPLS, default="triton_fused",
                   help="SAC attention backend for training (sisa_sac only). triton_fused raises instead of "
                        "silently falling back to torch")
    g.add_argument("--reader-tokens", choices=("T1", "T2"), default="T1",
                   help="T1 = 3 today slot CLS (pre-registered); T2 = 180 today minute tokens (ablation)")
    g.add_argument("--reader-day-offset", action="store_true",
                   help="ablation: add a 30-row day_offset embedding to the history tokens (off = NoPE order only)")
    g.add_argument("--sisa-check-mode", choices=("sync", "async", "off"), default="sync",
                   help="sisa.set_check_mode: sync raises FloatingPointError with a traceback on non-finite input")
    g.add_argument("--freeze-encoders", action="store_true",
                   help="ablation only: freeze feature_adapter + hourslot_encoder (the recipe trains them)")
    g.add_argument("--grad-accum", type=int, default=1,
                   help="split each batch into k micro-batches (same mean-BCE gradient; one clip/step/sched per batch)")
    g.add_argument("--slot-dropout", type=float, default=0.0,
                   help="ablation: drop history slots from history_mask with this prob. during training (0 = recipe)")
    g.add_argument("--summary-json", default=None, help="write a run summary JSON here")
    c = ap.add_argument_group("compact models (~5M / ~10M, trained from scratch; defaults = the 444M recipe)")
    c.add_argument("--model", choices=MODELS, default="v7_444m",
                   help="v7_444m = SISARoutineGuard (444M, v7 init); compact = CompactRoutineGuard")
    c.add_argument("--compact-preset", choices=sorted(COMPACT_PRESETS), default="S10")
    c.add_argument("--compact-family", choices=COMPACT_FAMILIES, default="sisa",
                   help="sisa = HourSISAEncoder + HistorySISAReader (all SAC SISA); v7 = v7 block types, scaled down")
    c.add_argument("--init", choices=("v7", "scratch"), default=None,
                   help="default v7 for v7_444m; compact is always scratch (no v7 load)")
    c.add_argument("--eval-split", choices=EVAL_SPLITS, default="test",
                   help="test = eval persons [n_train, n_train+n_eval), rng 9999 (the recipe); "
                        "val = [n_train+n_eval, n_train+2 n_eval), rng 7777 (LR selection)")
    return ap


def model_kind(args) -> str:
    return getattr(args, "model", "v7_444m") or "v7_444m"


def resolved_init(args) -> str:
    return "scratch" if model_kind(args) == "compact" else (getattr(args, "init", None) or "v7")


def july_literal(arch: dict) -> bool:
    """True on the 444M v7 path, whose stdout stays July-literal (no [setup] / summary / bce_real output)."""
    return (not is_compact(arch)) and arch.get("history_path", "v7") == "v7"


# ---------------------------------------------------------------------------------------------- eval split
def eval_split(args) -> str:
    return getattr(args, "eval_split", "test") or "test"


def eval_pids(args) -> np.ndarray:
    """test: np.arange(n_train, n_train + n_eval) exactly as the trainers had it; val: the next n_eval persons."""
    lo = args.n_train_persons + (args.n_eval_persons if eval_split(args) == "val" else 0)
    return np.arange(lo, lo + args.n_eval_persons)


def eval_rng(args) -> np.random.Generator:
    return np.random.default_rng(EVAL_RNG_SEED[eval_split(args)])


def split_note(args) -> str:
    """Suffix for the trainers' 'pool ...' line: empty on the test split (July-literal)."""
    if eval_split(args) == "test":
        return ""
    p = eval_pids(args)
    return f" eval_split={eval_split(args)} (persons {int(p[0])}..{int(p[-1])}, rng {EVAL_RNG_SEED[eval_split(args)]})"


def bce_logits(y, z) -> float:
    """mean BCEWithLogits(z, y) in float64 (the trainers' loss, over the eval set)."""
    y = np.asarray(y, np.float64); z = np.asarray(z, np.float64)
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def bce_suffix(rep: dict, stats: dict) -> str:
    """' bce_real=...' for the trainers' [init]/[ep] lines; empty on the 444M v7 path (July-literal stdout)."""
    if july_literal(rep["arch"]) or "bce_real" not in stats:
        return ""
    return f" bce_real={stats['bce_real']:.4f}"


def validate_args(args) -> None:
    if args.grad_accum < 1 or args.batch % args.grad_accum != 0:
        raise SystemExit(f"--grad-accum {args.grad_accum} must divide --batch {args.batch}")
    if not 0.0 <= args.slot_dropout < 1.0:
        raise SystemExit("--slot-dropout must be in [0, 1)")
    if model_kind(args) == "compact":
        fam = args.compact_family
        if getattr(args, "init", None) not in (None, "scratch"):
            raise SystemExit("--model compact trains from scratch (--init scratch): v7 weights do not fit its shapes")
        if args.freeze_encoders:
            raise SystemExit("--freeze-encoders makes no sense for a from-scratch compact model")
        if args.history_path not in ("v7", FAMILY_HISTORY_PATH[fam]):      # "v7" = the flag's default
            raise SystemExit(f"--compact-family {fam} uses history path {FAMILY_HISTORY_PATH[fam]}")
        if fam != "sisa" and (args.reader_tokens != "T1" or args.reader_day_offset):
            raise SystemExit("--reader-tokens/--reader-day-offset only apply to --compact-family sisa")
        return
    if resolved_init(args) != "v7":
        raise SystemExit("--init scratch is only pre-registered for --model compact")
    if args.history_path == "v7" and (args.reader_tokens != "T1" or args.reader_day_offset):
        raise SystemExit("--reader-tokens/--reader-day-offset only apply to --history-path sisa_sac")


def arch_from_args(args) -> dict:
    if model_kind(args) == "compact":
        fam = args.compact_family
        arch = {"family": "compact", "preset": args.compact_preset, "hour": fam,
                "history_path": FAMILY_HISTORY_PATH[fam]}
        if fam == "sisa":
            arch["attn_impl"] = args.attn_impl
            arch["reader"] = {"today_tokens": "minutes" if args.reader_tokens == "T2" else "slot",
                              "use_day_offset": bool(args.reader_day_offset)}
        return normalize_arch(arch)
    if args.history_path == "v7":
        return normalize_arch({"history_path": "v7"})
    reader = dict(READER_PRESETS[args.reader_preset])
    reader["attn_impl"] = args.attn_impl
    if args.reader_tokens == "T2":
        reader["today_tokens"] = "minutes"
    if args.reader_day_offset:
        reader["use_day_offset"] = True
    return normalize_arch({"history_path": "sisa_sac", "reader": reader})


# ---------------------------------------------------------------------------------------------- setup
def seed_all(seed: int) -> None:
    """Seed python, numpy's legacy global RNG and torch (CPU + all CUDA devices) before the model is built."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_writable(path: str, min_free_gb: float = 0.0) -> None:
    """Fail at start (not after ~50 min at torch.save) if ``path`` cannot be written."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"[check_writable] cannot create {d}: {e}")
    probe = os.path.join(d, f".write_probe_{os.getpid()}_{time.time_ns()}")
    try:
        with open(probe, "wb") as f:
            f.write(b"ok")
        os.remove(probe)
    except OSError as e:
        raise SystemExit(f"[check_writable] {d} is not writable ({e}); pass a path under "
                         "./outputs/p2sac/ (the /data mount is read-only)")
    if os.path.exists(path) and not os.access(path, os.W_OK):
        raise SystemExit(f"[check_writable] {path} exists and is not writable")
    if min_free_gb > 0:
        free = shutil.disk_usage(d).free / 1e9
        if free < min_free_gb:
            raise SystemExit(f"[check_writable] only {free:.1f} GB free under {d} (< {min_free_gb} GB)")


def _is_sac_module(m) -> bool:
    t = type(m)
    if t.__name__ in ("HistorySISAReader", "HourSISAEncoder"):
        return True
    sisa = sys.modules.get("sisa")
    if sisa is not None and hasattr(sisa, "SISAAttention") and isinstance(m, sisa.SISAAttention):
        return True
    return t.__name__ in ("SISAAttention", "SISABlock") and t.__module__.split(".")[0] == "sisa"


def safe_reinit(module, reinit_fn) -> None:
    """The trainers' ``reinit`` (norms 1/0, >=2-D N(0,.02), 1-D 0), refused on any SAC module:
    it would set forget_proj.bias 4->0, alpha_proj.bias -5->0, lambda_raw -1->0, W_C 0->N(0,.02)."""
    for m in module.modules():
        if _is_sac_module(m):
            raise RuntimeError(f"safe_reinit: {type(module).__name__} contains {type(m).__module__}."
                               f"{type(m).__name__}; use its reset_parameters() (SAC init) instead of reinit()")
    reinit_fn(module)


def param_report(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    by_module = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    replay = sum(v for n, v in by_module.items() if n not in NOT_ON_REPLAY_PATH)
    replay_trainable = sum(p.numel() for n, m in model.named_children() if n not in NOT_ON_REPLAY_PATH
                           for p in m.parameters() if p.requires_grad)
    rep = {"total": total, "trainable": trainable, "replay_path": replay, "replay_path_trainable": replay_trainable,
           "by_module": by_module, "buffers": sum(b.numel() for b in model.buffers())}
    reader = getattr(model, "history_reader", None)
    if reader is not None:
        rep["reader_per_layer"] = sum(p.numel() for p in reader.layers[0].parameters())
        rep["reader_n_layer"] = len(reader.layers)
    hour = getattr(model, "hourslot_encoder", None)
    if hour is not None and type(hour).__name__ in ("HourSISAEncoder", "HourSeqEncoder"):
        rep["hour_per_layer"] = sum(p.numel() for p in hour.layers[0].parameters())
        rep["hour_n_layer"] = len(hour.layers)
    return rep


def _sac_rep(rep: dict, model, device, check_mode: str, sac_mods: dict) -> None:
    import sisa

    sisa.set_check_mode(check_mode)
    first = sac_mods.get("history_reader") or next(iter(sac_mods.values()))
    rep["sisa"] = dict(first.sisa_provenance)
    rep["sisa_check_mode"] = check_mode
    rep["attn_impl_requested"] = first.cfg.attn_impl
    rep["attn_impl_resolved"] = resolve_attn_impl(model, device)   # raises now if triton_fused is unavailable
    try:
        rep["sisa_backends"] = sisa.backends.describe()
    except Exception as e:  # noqa: BLE001 - informational only
        rep["sisa_backends"] = f"describe() failed: {type(e).__name__}: {e}"


@torch.no_grad()
def lecun_normal_(module) -> None:
    """Scale-preserving init of every nn.Linear in ``module``: weight N(0, 1/fan_in), bias 0."""
    for m in module.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=m.in_features ** -0.5)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)


def setup_compact(args, device, reinit_fn, arch):
    """Compact model from scratch (no v7 load): SAC modules reset_parameters(), every other module the
    trainer's ``reinit`` via ``safe_reinit`` (norms 1/0, >=2-D N(0,.02), 1-D 0). Seeded by seed_all beforehand.

    The input path that has no normalisation in front of it -- ``feature_adapter`` (both families) and the v7
    family's ``hourslot_encoder.in_proj`` -- is then re-initialised scale-preserving (``lecun_normal_``):
    with N(0,.02) the minute content entering the v7 hour encoder is ~1e-3 of its unit-scale sinusoidal PE and
    is mostly lost to bf16 rounding (design doc section 2, 2026-10-27 amendment)."""
    model = build_model(arch).to(device)
    rep = {"arch": arch, "model": "compact", "init": "scratch",
           "load": {"init": "scratch", "ckpt": None, "n_missing": 0, "n_unexpected": 0}}
    sac_mods = model.sac_modules()
    own_mods = model.own_init_modules()          # = sac_mods for sisa; tf / mamba: their reference init
    reset = []
    for name, child in model.named_children():
        if name in sac_mods:
            child.reset_parameters(); reset.append(f"{name}:reset_parameters(SAC init)")
        elif name in own_mods:
            child.reset_parameters(); reset.append(f"{name}:reset_parameters({arch['hour']} reference init)")
        else:
            safe_reinit(child, reinit_fn)
            if name == "feature_adapter":
                lecun_normal_(child); reset.append(f"{name}:reinit+lecun_normal")
            elif name == "hourslot_encoder" and isinstance(getattr(child, "in_proj", None), torch.nn.Linear):
                lecun_normal_(child.in_proj); reset.append(f"{name}:reinit+in_proj:lecun_normal")
            else:
                reset.append(f"{name}:reinit")
    rep["reset"] = reset
    if sac_mods:
        _sac_rep(rep, model, device, args.sisa_check_mode, sac_mods)
        rep["attn_impl_resolved_by_module"] = resolve_attn_impls(model, device)
    rep["frozen"] = []
    rep["params"] = param_report(model)
    p = rep["params"]
    print(f"[setup] model=compact preset={arch['preset']} family={arch['hour']} history_path={arch['history_path']} "
          f"params={p['total']:,} trainable={p['trainable']:,} init=scratch reset={reset} "
          f"attn_impl={rep.get('attn_impl_resolved', 'n/a')} by_module={rep.get('attn_impl_resolved_by_module', {})} "
          f"eval_split={eval_split(args)}", flush=True)
    return model, rep


def setup_model(args, device, reinit_fn):
    """Build (seeded beforehand by ``seed_all``), load v7, apply ``--reset-history``. Returns (model, report).

    v7:       SISARoutineGuard().to(device); load v7 (strict=False, key sets asserted);
              reinit(history_encoder); reinit(query_refiner); reinit(heads)        -- the July order
    sisa_sac: history_reader built instead (311 keys missing from v7, 348 v7 keys unused);
              history_reader.reset_parameters() (SAC init); reinit(heads) (plain Linear -> recipe's reinit)
    """
    assert_clean_env()
    validate_args(args)
    arch = arch_from_args(args)
    if is_compact(arch):
        return setup_compact(args, device, reinit_fn, arch)
    model = build_model(arch).to(device)
    rep = {"arch": arch, "load": load_v7_init(model, args.ckpt)}
    reset = []
    if args.reset_history:
        if arch["history_path"] == "v7":
            safe_reinit(model.history_encoder, reinit_fn); reset.append("history_encoder:reinit")
            safe_reinit(model.query_refiner, reinit_fn); reset.append("query_refiner:reinit")
        else:
            model.history_reader.reset_parameters(); reset.append("history_reader:reset_parameters(SAC init)")
        safe_reinit(model.heads, reinit_fn); reset.append("heads:reinit")
    rep["reset"] = reset
    if arch["history_path"] == "sisa_sac":
        import sisa

        sisa.set_check_mode(args.sisa_check_mode)
        rep["sisa"] = dict(model.history_reader.sisa_provenance)
        rep["sisa_check_mode"] = args.sisa_check_mode
        rep["attn_impl_requested"] = model.history_reader.cfg.attn_impl
        rep["attn_impl_resolved"] = resolve_attn_impl(model, device)   # raises now if triton_fused is unavailable
        try:
            rep["sisa_backends"] = sisa.backends.describe()
        except Exception as e:  # noqa: BLE001 - informational only
            rep["sisa_backends"] = f"describe() failed: {type(e).__name__}: {e}"
    if args.freeze_encoders:
        model.feature_adapter.requires_grad_(False)
        model.hourslot_encoder.requires_grad_(False)
    rep["frozen"] = ["feature_adapter", "hourslot_encoder"] if args.freeze_encoders else []
    rep["params"] = param_report(model)
    p = rep["params"]
    if arch["history_path"] != "v7":     # v7 path: stdout stays July-literal; the same facts go to --summary-json
        print(f"[setup] history_path={arch['history_path']} params={p['total']:,} replay_path={p['replay_path']:,} "
              f"trainable_replay={p['replay_path_trainable']:,} load: missing={rep['load']['n_missing']} "
              f"unexpected={rep['load']['n_unexpected']} reset={reset} "
              f"attn_impl={rep.get('attn_impl_resolved', 'n/a')}", flush=True)
    return model, rep


def reset_message(rep: dict, v7_line: str, sac_fmt: str = "[reset-history] {}") -> str:
    """The trainer's ``[reset-history]`` line: July's literal ``v7_line`` on the v7 path (so a v7 log diffs clean
    against the July logs), ``sac_fmt`` filled with the reset list on the sisa_sac path; compact models (from
    scratch, nothing kept) get their own line."""
    if is_compact(rep["arch"]):
        return "[init] scratch: " + " + ".join(rep["reset"])
    if rep["arch"]["history_path"] == "v7":
        return v7_line
    return sac_fmt.format(" + ".join(rep["reset"]))


# ---------------------------------------------------------------------------------------------- train-step helpers
def make_slot_dropout_gen(seed: int) -> torch.Generator:
    """Separate CPU generator, so the numpy data stream (default_rng(seed+1)) is unchanged."""
    return torch.Generator().manual_seed(int(seed) * 7919 + 17)


def apply_slot_dropout(kw: dict, p: float, gen: torch.Generator) -> dict:
    hm = kw["history_mask"]
    keep = (torch.rand(hm.shape, generator=gen) >= p)
    keep[keep.sum(1) == 0, -1] = True              # at least one valid slot per sample (v7 MHA needs one)
    kw["history_mask"] = hm * keep.to(device=hm.device, dtype=hm.dtype)
    return kw


def accum_backward(model, bce, hn, kw, yt, k: int):
    """``--grad-accum k``: k equal micro-batches, each loss scaled by 1/k -> the same mean-BCE gradient as one
    batch (no layer couples samples). The caller zeroes grads before and clips/steps once after."""
    bs = yt.shape[0]
    mb = bs // k
    total = torch.zeros((), device=yt.device)
    for i in range(k):
        sl = slice(i * mb, (i + 1) * mb)
        kw_i = {key: v[sl] for key, v in kw.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(hn.device.type == "cuda")):
            out = model.forward_replay(history_features_norm=hn[sl], **kw_i)
            loss = bce(out["anomaly_logit"].squeeze(-1), yt[sl])
        (loss / k).backward()
        total = total + loss.detach().float() / k
    return total


# ---------------------------------------------------------------------------------------------- SAC diagnostics
@torch.no_grad()
def sac_diag(model, replay_kw: dict) -> list | None:
    """Per reader layer: lambda, ||W_C||, ||W_B||, mean |content| / |SSM| / |forget| score terms over the causal
    pairs of one batch, plus per-token forget/decay. Adapted from backbone_compare/run_meta.py:sac_diag
    (inputs captured with forward pre-hooks on each sisa.SISAAttention). ssm/content ~ 0 => effectively FoX-NoPE."""
    import torch.nn.functional as F

    reader = getattr(model, "history_reader", None)
    if reader is None:
        return None
    caps, hooks = {}, []
    for i, layer in enumerate(reader.layers):
        hooks.append(layer.attn.register_forward_pre_hook(lambda mod, args, i=i: caps.__setitem__(i, args[0].detach())))
    was_training = model.training
    model.eval()
    try:
        dev = next(model.parameters()).device
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            model.forward_replay(**replay_kw)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    out = []
    for i, layer in enumerate(reader.layers):
        at = layer.attn
        x = caps[i].float()
        q, k, v, c, b, g, fg, _ = at._prepare(x)          # autocast off here -> float32
        q, k, c, b = q.float(), k.float(), c.float(), b.float()
        L = q.shape[2]
        pos = torch.arange(L, device=q.device)
        causal = (pos[None, :] <= pos[:, None]).float()
        n = causal.sum() * q.shape[0] * q.shape[1]
        content = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
        dg = (g[:, :, :, None] - g[:, :, None, :]).masked_fill(causal[None, None] == 0, 0.0)
        ssm = at.lam().view(1, -1, 1, 1) * torch.exp(dg) * (c @ b.transpose(-1, -2))
        forget = fg[:, :, :, None] - fg[:, :, None, :]

        def mean_abs(t):
            return float((t.abs() * causal).sum() / n)

        z = at._forget_logits(x)
        a = at.alpha_proj(x)
        mc, ms, mf = mean_abs(content), mean_abs(ssm), mean_abs(forget)
        out.append({"layer": i, "L": L,
                    "lambda": [round(float(t), 5) for t in at.lam()],
                    "W_C_fro": float(at.W_C.weight.norm()), "W_B_fro": float(at.W_B.weight.norm()),
                    "mean_abs_content": mc, "mean_abs_ssm": ms, "mean_abs_forget": mf,
                    "ssm_over_content": (ms / mc) if mc > 0 else float("nan"),
                    "forget_per_token": float(-F.logsigmoid(z.float()).mean()),
                    "decay_per_token": float(F.softplus(a.float()).mean()),
                    "forget_bias_mean": float(at.forget_proj.bias.float().mean()),
                    "alpha_bias_mean": float(at.alpha_proj.bias.float().mean())})
    return out


def safe_sac_diag(model, H, T, normalizer, device, to_kw):
    """``sac_diag`` on one eval batch; never raises (the checkpoint is already saved when it runs)."""
    if getattr(model, "history_reader", None) is None or not _is_sac_module(model.history_reader):
        return None                                # v7 path, or the compact tf / mamba reader (no SAC blocks)
    try:
        return sac_diag(model, replay_kw_from_batch(H, T, normalizer, device, to_kw))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def replay_kw_from_batch(H, T, normalizer, device, to_kw) -> dict:
    """forward_replay kwargs for one (H, T) numpy batch, exactly as the trainers' evaluate() builds them."""
    bs = H.shape[0]
    hn = torch.from_numpy(normalizer.transform(H)).float().to(device)
    tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
    kw = to_kw(bs, device, tn)
    kw["history_features_norm"] = hn
    return kw


# ---------------------------------------------------------------------------------------------- summary
def sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def files_sha256(script: str | None = None) -> dict:
    out = {}
    if script:
        out[os.path.relpath(os.path.abspath(script), REPO_ROOT)] = sha256_file(script)
    for rel in TRACKED_FILES:
        out[rel] = sha256_file(os.path.join(REPO_ROOT, rel))
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else str(o)          # strict JSON: NaN -> null, inf -> "inf"
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def write_summary(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_jsonable(payload), f, indent=1)
    os.replace(tmp, path)


class RunLog:
    """Collects what ``write_summary`` needs; the trainers' own print lines are unchanged (on the v7 path the
    trainer's stdout is July-literal: no [setup] / summary lines, July's [reset-history] text)."""

    def __init__(self, task: str, args, rep: dict, device):
        self.task, self.args, self.rep, self.device = task, args, rep, torch.device(device)
        self.t0 = time.time()
        self.started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.init = None
        self.epochs = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def log_init(self, **metrics):
        self.init = metrics

    def log_epoch(self, epoch: int, train_s: float, eval_s: float, steps: int, **metrics):
        self.epochs.append({"epoch": epoch, "train_s": train_s, "eval_s": eval_s,
                            "s_per_step": train_s / max(steps, 1), **metrics})

    def finish(self, model, out_ckpt: str, sac=None, extra: dict | None = None) -> dict:
        cuda = self.device.type == "cuda"
        train_s = sum(e["train_s"] for e in self.epochs)
        steps = self.args.epochs * self.args.steps
        payload = {
            "task": self.task,
            "argv": sys.argv,
            "args": vars(self.args),
            "started_utc": self.started,
            "wall_s": time.time() - self.t0,
            "s_per_step": train_s / max(steps, 1),
            "max_memory_allocated": torch.cuda.max_memory_allocated(self.device) if cuda else None,
            "max_memory_allocated_gib": (torch.cuda.max_memory_allocated(self.device) / 2**30) if cuda else None,
            "device": torch.cuda.get_device_name(self.device) if cuda else str(self.device),
            "torch": torch.__version__,
            "setup": self.rep,
            "attn_impl_resolved": self.rep.get("attn_impl_resolved", "n/a (v7 path)"),
            "attn_impl_resolved_by_module": self.rep.get("attn_impl_resolved_by_module"),
            "model": self.rep.get("model", "v7_444m"),
            "eval_split": eval_split(self.args),
            "eval_rng_seed": EVAL_RNG_SEED[eval_split(self.args)],
            "params_total": (self.rep.get("params") or {}).get("total"),
            "lr": getattr(self.args, "lr", None),
            "init": self.init,
            "epochs": self.epochs,
            "final": self.epochs[-1] if self.epochs else None,
            "out_ckpt": os.path.abspath(out_ckpt),
            "files_sha256": files_sha256(sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") else None),
            "sac_diag": sac,
        }
        if extra:
            payload.update(extra)
        if getattr(self.args, "summary_json", None):
            write_summary(self.args.summary_json, payload)
            if not july_literal(self.rep.get("arch", {})):   # 444M v7 stdout stays July-literal
                print(f"summary -> {self.args.summary_json}", flush=True)
        return payload
