"""Build / load SISARoutineGuard by an ``arch`` dict (paper-2: v7 path vs official SAC SISA path).

arch = {"history_path": "v7"}                                   -> SISARoutineGuard() (v7, unchanged)
arch = {"history_path": "sisa_sac", "reader": {...reader cfg}}  -> history_reader = HistorySISAReader
arch = {"family": "compact", "preset": "S10"|"S5", "hour": "sisa"|"v7"|"tf"|"mamba", ...}
                                                                -> CompactRoutineGuard (src/models/compact.py;
                                                                   ~10M / ~5M replay-path models, see normalize_arch)

Fine-tune checkpoints written by the trainers carry ``{"model": state_dict, "arch": arch}``;
``load_for_eval`` rebuilds from ``arch`` and loads with ``strict=True``. Old checkpoints
without ``arch`` are v7 and load with ``strict=False``, exactly as the scripts did before.
"""
from __future__ import annotations

import os

import torch

from src.models.compact import COMPACT_FAMILIES, COMPACT_PRESETS, FAMILY_HISTORY_PATH, CompactRoutineGuard, preset_cfg
from src.models.full_model import HISTORY_PATHS, SISARoutineGuard

# Option A of the arch map: d_head 64 / d_state 32 (Triton shapes), 239,521,632 reader parameters.
READER_PRESETS: dict[str, dict] = {
    "A": dict(d_model=1024, n_layer=18, n_head=16, d_ff=2528, d_state=32),
}
READER_PREFIX = "history_reader."
V7_REPLACED_PREFIXES = ("history_encoder.", "query_refiner.")
# Either variable silently changes every v7 SISABlock (incl. the reused hourslot_encoder); with
# strict=False the v7 gate weights would then be dropped without an error.
FORBIDDEN_ENV = ("RG_BACKBONE", "SISA_REPO_PATH")


def assert_clean_env() -> None:
    bad = {k: os.environ[k] for k in FORBIDDEN_ENV if os.environ.get(k)}
    if bad:
        raise RuntimeError(f"{sorted(bad)} must be unset for the v7-initialised runs (got {bad}); they swap "
                           "the hourslot/minute SISABlock backend and v7 weights would be skipped silently")


COMPACT_READER_OPTS = {"today_tokens": "slot", "use_day_offset": False}


def is_compact(arch: dict | None) -> bool:
    return isinstance(arch, dict) and arch.get("family") == "compact"


def normalize_compact_arch(arch: dict) -> dict:
    """Canonical compact arch::

        {"family": "compact", "preset": "S10"|"S5", "hour": "sisa"|"v7", "history_path": "sisa_sac"|"v7",
         "cfg": {...the preset's dims, written out...},
         "attn_impl": "auto"|...,                                   (sisa family only; hour encoder AND reader)
         "reader": {"today_tokens": "slot"|"minutes", "use_day_offset": bool}}   (sisa family only)

    ``cfg`` may override preset dims (same keys only); the resolved dims are stored in checkpoints, so a
    checkpoint rebuilds even if the preset table changes later."""
    arch = dict(arch)
    preset, hour = arch.get("preset", "S10"), arch.get("hour", "sisa")
    if preset not in COMPACT_PRESETS:
        raise ValueError(f"compact preset must be one of {sorted(COMPACT_PRESETS)}, got {preset!r}")
    if hour not in COMPACT_FAMILIES:
        raise ValueError(f"compact hour/family must be one of {COMPACT_FAMILIES}, got {hour!r}")
    hp = arch.get("history_path", FAMILY_HISTORY_PATH[hour])
    if hp != FAMILY_HISTORY_PATH[hour]:
        raise ValueError(f"compact family {hour!r} uses history_path {FAMILY_HISTORY_PATH[hour]!r}, got {hp!r}")
    cfg = preset_cfg(preset, hour)
    over = dict(arch.get("cfg") or {})
    bad = sorted(set(over) - set(cfg))
    if bad:
        raise ValueError(f"compact cfg: unknown keys {bad} for family {hour!r}")
    cfg.update(over)
    out = {"family": "compact", "preset": preset, "hour": hour, "history_path": hp, "cfg": cfg}
    if hour == "sisa":
        out["attn_impl"] = arch.get("attn_impl", "auto")
        reader = dict(COMPACT_READER_OPTS)
        given = dict(arch.get("reader") or {})
        bad = sorted(set(given) - set(reader))
        if bad:
            raise ValueError(f"compact reader options: unknown keys {bad} (allowed {sorted(reader)})")
        reader.update(given)
        out["reader"] = reader
    elif arch.get("reader") or arch.get("attn_impl") not in (None, "auto"):
        raise ValueError(f"compact {hour} family has no SAC reader / attn_impl")
    return out


def normalize_arch(arch: dict | None) -> dict:
    """Canonical arch dict. ``reader`` may be a preset name, a cfg dict or missing (= preset A)."""
    if is_compact(arch):
        return normalize_compact_arch(arch)
    if isinstance(arch, dict) and arch.get("family") not in (None, "v7_444m"):
        raise ValueError(f"unknown model family {arch.get('family')!r} (expected 'compact' or none)")
    arch = {"history_path": "v7"} if arch is None else dict(arch)
    hp = arch.get("history_path", "v7")
    if hp not in HISTORY_PATHS:
        raise ValueError(f"history_path must be one of {HISTORY_PATHS}, got {hp!r}")
    if hp == "v7":
        if arch.get("reader"):
            raise ValueError("arch: 'reader' is only valid with history_path='sisa_sac'")
        return {"history_path": "v7"}
    reader = arch.get("reader")
    if reader is None:
        reader = dict(READER_PRESETS["A"])
    elif isinstance(reader, str):
        reader = dict(READER_PRESETS[reader])
    else:
        reader = dict(reader)
    return {"history_path": "sisa_sac", "reader": reader}


def build_model(arch: dict | None = None) -> SISARoutineGuard:
    arch = normalize_arch(arch)
    if is_compact(arch):
        reader_extra = None
        if arch["hour"] == "sisa":
            r = arch["reader"]
            reader_extra = {"today_tokens": r["today_tokens"], "use_day_offset": bool(r["use_day_offset"])}
        return CompactRoutineGuard(arch["hour"], arch["cfg"], attn_impl=arch.get("attn_impl", "auto"),
                                   reader_extra=reader_extra)
    if arch["history_path"] == "v7":
        return SISARoutineGuard()                      # byte-for-byte the July construction
    return SISARoutineGuard(history_path="sisa_sac", reader_cfg=arch["reader"])


def load_state(path: str, mmap: bool = False):
    """``torch.load`` as the trainers do (map_location cpu); returns (raw checkpoint, state_dict).

    weights_only=False is explicit (the July runs predate the torch 2.6 default flip; v7's checkpoint holds a
    plain 'config' dict next to the tensors); only our own checkpoints are loaded here."""
    kw = {"map_location": "cpu", "weights_only": False}
    if mmap:
        kw["mmap"] = True
    ck = torch.load(path, **kw)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    return ck, state


def _count_prefix(keys, prefixes) -> dict:
    out = {}
    for p in prefixes:
        out[p.rstrip(".")] = sum(1 for k in keys if k.startswith(p))
    return out


def check_v7_load(model: torch.nn.Module, state_keys, missing, unexpected) -> dict:
    """Assert the exact key sets of a v7 -> model load (strict=False hides mismatches otherwise).

    v7 path:       missing == unexpected == [] (890 keys).
    sisa_sac path: missing == every ``history_reader.*`` key of the model (311 for preset A) and
                   unexpected == every ``history_encoder.*`` / ``query_refiner.*`` key of the
                   checkpoint (225 + 123 = 348); every other tensor loads.
    """
    missing, unexpected = sorted(missing), sorted(unexpected)
    state_keys = list(state_keys)
    model_keys = list(model.state_dict().keys())
    hp = getattr(model, "history_path", "v7")
    rep = {
        "history_path": hp,
        "n_model_keys": len(model_keys),
        "n_ckpt_keys": len(state_keys),
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
        "missing_by_prefix": _count_prefix(missing, (READER_PREFIX,)),
        "unexpected_by_prefix": _count_prefix(unexpected, V7_REPLACED_PREFIXES),
        "n_loaded": len(model_keys) - len(missing),
    }
    if hp == "v7":
        if missing or unexpected:
            raise RuntimeError(f"v7 load is not exact: missing={missing[:8]}... ({len(missing)}) "
                               f"unexpected={unexpected[:8]}... ({len(unexpected)})")
        return rep
    exp_missing = sorted(k for k in model_keys if k.startswith(READER_PREFIX))
    exp_unexpected = sorted(k for k in state_keys if k.startswith(V7_REPLACED_PREFIXES))
    if missing != exp_missing:
        extra = sorted(set(missing) - set(exp_missing))
        lost = sorted(set(exp_missing) - set(missing))
        raise RuntimeError(f"sisa_sac load: missing keys outside history_reader.* {extra[:8]} "
                           f"or history_reader keys found in the v7 checkpoint {lost[:8]}")
    if unexpected != exp_unexpected:
        extra = sorted(set(unexpected) - set(exp_unexpected))
        raise RuntimeError(f"sisa_sac load: unexpected keys outside history_encoder/query_refiner: {extra[:8]}")
    return rep


def load_v7_init(model: torch.nn.Module, path: str, mmap: bool = False) -> dict:
    """Load the v7 checkpoint into ``model`` (strict=False, as the recipe) and assert the key sets."""
    ck, state = load_state(path, mmap=mmap)
    missing, unexpected = model.load_state_dict(state, strict=False)
    rep = check_v7_load(model, state.keys(), missing, unexpected)
    rep["ckpt"] = os.path.abspath(path)
    try:
        st = os.stat(path)
        rep["ckpt_bytes"], rep["ckpt_mtime"] = int(st.st_size), int(st.st_mtime)
    except OSError:
        pass
    if isinstance(ck, dict):
        for k in ("epoch", "val_loss"):
            if k in ck and isinstance(ck[k], (int, float)):
                rep[f"ckpt_{k}"] = ck[k]
    return rep


SAC_MODULE_NAMES = ("hourslot_encoder", "history_reader")   # modules that may hold SAC SISA blocks (cfg: SISAConfig)


def sac_modules(model: torch.nn.Module) -> dict:
    """name -> module for every SAC SISA module of the model (reader; compact sisa family: also the hour encoder)."""
    out = {}
    for name in SAC_MODULE_NAMES:
        m = getattr(model, name, None)
        if m is not None and hasattr(m, "cfg") and hasattr(m, "set_attn_impl"):
            out[name] = m
    return out


def resolve_attn_impls(model: torch.nn.Module, device, autocast_dtype=torch.bfloat16) -> dict:
    """name -> the attention implementation each SAC module will use on ``device`` under bf16 autocast."""
    return {name: _resolve_cfg_impl(m.cfg, device, autocast_dtype) for name, m in sac_modules(model).items()}


def resolve_attn_impl(model: torch.nn.Module, device, autocast_dtype=torch.bfloat16) -> str:
    """The attention implementation the SAC modules will use on ``device`` under bf16 autocast.

    444M sisa_sac: the reader's (unchanged). Compact sisa family: the common value of the hour encoder and
    the reader, or ``"hourslot_encoder=X,history_reader=Y"`` if they differ. No SAC module: ``n/a (v7 path)``."""
    impls = resolve_attn_impls(model, device, autocast_dtype)
    if not impls:
        return "n/a (v7 path)"
    vals = set(impls.values())
    if len(vals) == 1:
        return vals.pop()
    return ",".join(f"{k}={v}" for k, v in impls.items())


def _resolve_cfg_impl(cfg, device, autocast_dtype=torch.bfloat16) -> str:
    dev = torch.device(device)
    if dev.type != "cuda":
        if cfg.attn_impl in ("auto", "torch"):
            return "torch"
        raise ValueError(f"attn_impl={cfg.attn_impl!r} needs CUDA (device {dev})")
    import sisa

    x = torch.zeros(1, 8, cfg.d_model, device=dev)
    with torch.autocast("cuda", dtype=autocast_dtype):
        return sisa.backends.select_impl(cfg.attn_impl, x, cfg)


def load_for_eval(path: str, device="cuda", attn_impl: str = "auto", builder=build_model, mmap: bool = False):
    """Rebuild the model a checkpoint was trained with and load it. Returns ``(model, info)``.

    * checkpoint with ``arch``: build from it (reader ``attn_impl`` overridden, default ``auto``)
      and ``load_state_dict(strict=True)``.
    * old checkpoint without ``arch``: v7, ``strict=False`` as the eval scripts did before; a
      checkpoint that holds ``history_reader.*`` keys but no ``arch`` is refused.
    """
    assert_clean_env()
    ck, state = load_state(path, mmap=mmap)
    arch = ck.get("arch") if isinstance(ck, dict) else None
    info = {"ckpt": os.path.abspath(path)}
    if arch is None:
        if any(k.startswith(READER_PREFIX) for k in state):
            raise RuntimeError(f"{path}: has history_reader.* keys but no 'arch'; cannot rebuild it safely")
        if any(k.startswith("hourslot_encoder.layers.") for k in state):
            raise RuntimeError(f"{path}: has SAC hour-encoder keys but no 'arch'; cannot rebuild it safely")
        arch = {"history_path": "v7"}
        model = builder(arch)
        missing, unexpected = model.load_state_dict(state, strict=False)
        info.update(legacy=True, strict=False, n_missing=len(missing), n_unexpected=len(unexpected))
    else:
        arch = normalize_arch(arch)
        if is_compact(arch):
            if arch["hour"] == "sisa":
                arch["attn_impl"] = attn_impl                 # hour encoder AND reader
        elif arch["history_path"] == "sisa_sac":
            arch["reader"]["attn_impl"] = attn_impl
        model = builder(arch)
        model.load_state_dict(state, strict=True)
        info.update(legacy=False, strict=True, n_missing=0, n_unexpected=0)
    info["arch"] = arch
    model = model.to(device).eval()
    sac = sac_modules(model)
    if sac:
        first = sac.get("history_reader") or next(iter(sac.values()))
        info["sisa"] = dict(first.sisa_provenance)
        info["attn_impl_requested"] = first.cfg.attn_impl
        info["attn_impl_resolved"] = resolve_attn_impl(model, device)
        if is_compact(arch):
            info["attn_impl_resolved_by_module"] = resolve_attn_impls(model, device)
    return model, info
