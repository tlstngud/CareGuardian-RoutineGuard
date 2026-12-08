"""CompactRoutineGuard — the ~5M / ~10M replay-path models (paper-2 compact experiment, 2026-10-27).

Only the modules ``forward_replay`` / ``forward_slot`` use are built:

    feature_adapter -> hourslot_encoder -> history path -> heads

``patch_encoder``, ``minute_encoder`` and ``vitalguard`` (unused on the replay path) are ``None``.
``forward_slot`` / ``forward_replay`` are inherited unchanged from ``SISARoutineGuard`` and the
attribute names are the same, so every trainer / eval script works on the compact models.

Four families at the same budget, every width ``d``, ``d_head = 64`` (n_head = d/64), ``d_state = 32``
(the SAC Triton kernel shapes; Mamba-2: headdim 64, d_state 128 = the mamba_ssm defaults):

  sisa  FeatureMinuteAdapter(12, d, d) -> HourSISAEncoder (causal SAC blocks, [minutes | HOUR_READ])
        -> HistorySISAReader(in_dim=d, d_model=d) (T1; T2 = 180 minute tokens as the ablation)
        -> OutputHeads(d)                                         history_path = "sisa_sac"
  v7    FeatureMinuteAdapter(12, d, d) -> HourSlotEncoder(d, d, n_heads=d/64)
        -> HistoryEncoder(d) + QueryRefiner(d) (v7 block types, scaled down) -> OutputHeads(d)
                                                                  history_path = "v7"
  tf    FeatureMinuteAdapter(12, d, d) -> HourSeqEncoder("tf") -> HistorySeqReader("tf") -> OutputHeads(d)
        (the sisa skeleton with Llama-style RoPE Transformer blocks; amendment 2)    history_path = "tf"
  mamba FeatureMinuteAdapter(12, d, d) -> HourSeqEncoder("mamba") -> HistorySeqReader("mamba") -> OutputHeads(d)
        (the sisa skeleton with Mamba-2 / SSD blocks; amendment 2)                   history_path = "mamba"

Exact parameter counts of every preset are asserted in tests/test_compact.py and recorded in the
design doc (section 6).
"""
from __future__ import annotations

import copy

import torch.nn as nn

from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.full_model import SISARoutineGuard
from src.models.heads import OutputHeads
from src.models.tiers.history_encoder import HistoryEncoder
from src.models.tiers.hourslot_encoder import HourSlotEncoder
from src.models.tiers.query_refiner import QueryRefiner

COMPACT_FAMILIES = ("sisa", "v7", "tf", "mamba")
SEQ_FAMILIES = ("tf", "mamba")                  # src/models/tiers/seq_baselines.py (amendment 2, 2026-10-27)
FAMILY_HISTORY_PATH = {"sisa": "sisa_sac", "v7": "v7", "tf": "tf", "mamba": "mamba"}

# Pre-registered presets (design doc §1). sisa: hour : reader layers ~ 37 : 63, SAC d_ff = 8/3 d rounded to
# a multiple of 16. v7: same d / heads, block counts (hour, history_encoder, query_refiner) closest to v7's
# 10 : 10 : 6 with the total within +-5 % of the sisa preset of the same size AND of the nominal size
# (rule and tie-breaks: select_v7_blocks(); tests/test_compact.py checks it returns these).
# Amendment 2 (2026-10-27, before any tf / mamba run): tf = the sisa preset's d / heads / hour : reader layers with
# Llama-style RoPE blocks, d_ff = the multiple of 16 whose total is closest to the sisa preset (select_tf_d_ff);
# mamba = Mamba-2 reference block (d_state 128, headdim 64, expand 2, d_conv 4), the total layer count whose total
# is closest to the sisa preset, split hour : reader closest to the sisa preset's share (select_mamba_layers).
COMPACT_PRESETS: dict[str, dict[str, dict]] = {
    "S10": {
        "sisa": dict(d_model=256, n_head=4, d_ff=688, d_state=32, hour_layers=4, reader_layers=7),
        "v7": dict(d_model=256, n_head=4, hour_blocks=4, history_blocks=3, refiner_blocks=3),
        "tf": dict(d_model=256, n_head=4, d_ff=800, hour_layers=4, reader_layers=7),
        "mamba": dict(d_model=256, d_state=128, headdim=64, expand=2, d_conv=4, hour_layers=8, reader_layers=13),
    },
    "S5": {
        "sisa": dict(d_model=192, n_head=3, d_ff=512, d_state=32, hour_layers=4, reader_layers=6),
        "v7": dict(d_model=192, n_head=3, hour_blocks=4, history_blocks=3, refiner_blocks=2),
        "tf": dict(d_model=192, n_head=3, d_ff=592, hour_layers=4, reader_layers=6),
        "mamba": dict(d_model=192, d_state=128, headdim=64, expand=2, d_conv=4, hour_layers=7, reader_layers=11),
    },
}
# Exact counts (instantiated; tests/test_compact.py asserts them). "buffers" = HourSlotEncoder.minute_pe.
COMPACT_PARAM_COUNTS: dict[str, dict[str, int]] = {
    "S10": {"sisa": 9_863_946, "v7": 9_613_702, "tf": 9_886_342, "mamba": 10_012_798},
    "S5": {"sisa": 5_035_968, "v7": 4_847_142, "tf": 5_024_358, "mamba": 5_091_114},
}
COMPACT_BUFFER_COUNTS = {"S10": {"sisa": 0, "v7": 15_360}, "S5": {"sisa": 0, "v7": 11_520}}
PARAM_TARGETS = {"S10": 10_000_000, "S5": 5_000_000}


def sac_d_ff(d: int) -> int:
    """8/3 * d rounded to a multiple of 16 (d=256 -> 688, d=192 -> 512)."""
    return int(round(8 * d / 3 / 16)) * 16


def preset_cfg(preset: str, family: str) -> dict:
    if preset not in COMPACT_PRESETS:
        raise ValueError(f"compact preset must be one of {sorted(COMPACT_PRESETS)}, got {preset!r}")
    if family not in COMPACT_FAMILIES:
        raise ValueError(f"compact family must be one of {COMPACT_FAMILIES}, got {family!r}")
    return copy.deepcopy(COMPACT_PRESETS[preset][family])


class CompactRoutineGuard(SISARoutineGuard):
    """SISARoutineGuard subclass that builds only the replay path (see module docstring).

    ``cfg`` is the family's preset dict (``COMPACT_PRESETS[preset][family]``, possibly overridden);
    ``reader_extra`` holds reader-only options (``today_tokens``, ``use_day_offset``) for the sisa family.
    """

    def __init__(self, family: str = "sisa", cfg: dict | None = None, attn_impl: str = "auto",
                 reader_extra: dict | None = None):
        nn.Module.__init__(self)                       # NOT SISARoutineGuard.__init__ (would build the 444M parts)
        if family not in COMPACT_FAMILIES:
            raise ValueError(f"compact family must be one of {COMPACT_FAMILIES}, got {family!r}")
        cfg = dict(cfg if cfg is not None else COMPACT_PRESETS["S10"][family])
        self.family = family
        self.history_path = FAMILY_HISTORY_PATH[family]
        self.compact_cfg = dict(cfg)
        d = int(cfg["d_model"])
        if family == "mamba":
            hd, di = int(cfg["headdim"]), int(cfg["expand"]) * d
            if hd != 64 or di % hd != 0:
                raise ValueError(f"compact mamba presets use headdim = 64 dividing expand*d_model (got {hd}, {di})")
        else:
            h = int(cfg["n_head"])
            if d % h != 0 or d // h != 64:
                raise ValueError(f"compact presets use d_head = 64 (got d_model={d}, n_head={h})")
        self.patch_encoder = None
        self.minute_encoder = None
        self.vitalguard = None
        self.feature_adapter = FeatureMinuteAdapter(in_dim=12, hidden_dim=d, out_dim=d)
        if family == "sisa":
            from src.models.tiers.hour_sisa_encoder import HourSISAEncoder
            from src.models.tiers.history_reader import HistorySISAReader

            self.hourslot_encoder = HourSISAEncoder(in_dim=d, d_model=d, n_layer=int(cfg["hour_layers"]), n_head=h,
                                                    d_ff=int(cfg["d_ff"]), d_state=int(cfg["d_state"]),
                                                    attn_impl=attn_impl)
            self.history_reader = HistorySISAReader(in_dim=d, d_model=d, n_layer=int(cfg["reader_layers"]), n_head=h,
                                                    d_ff=int(cfg["d_ff"]), d_state=int(cfg["d_state"]),
                                                    attn_impl=attn_impl, **(reader_extra or {}))
        elif family in SEQ_FAMILIES:
            if reader_extra:
                raise ValueError("reader options (T2 / day_offset) only apply to the compact sisa family")
            from src.models.tiers.seq_baselines import HistorySeqReader, HourSeqEncoder

            kw = seq_block_kw(family, cfg)
            self.hourslot_encoder = HourSeqEncoder(family, in_dim=d, d_model=d, n_layer=int(cfg["hour_layers"]), **kw)
            self.history_reader = HistorySeqReader(family, in_dim=d, d_model=d, n_layer=int(cfg["reader_layers"]), **kw)
        else:
            if reader_extra:
                raise ValueError("reader options (T2 / day_offset) only apply to the compact sisa family")
            self.hourslot_encoder = HourSlotEncoder(in_dim=d, hidden_dim=d, n_blocks=int(cfg["hour_blocks"]), n_heads=h)
            self.history_encoder = HistoryEncoder(hidden_dim=d, n_blocks=int(cfg["history_blocks"]), n_heads=h)
            self.query_refiner = QueryRefiner(hidden_dim=d, n_blocks=int(cfg["refiner_blocks"]), n_heads=h)
        self.heads = OutputHeads(in_dim=d)

    def encode_daily_patch_tokens(self, *a, **k):    # phone route: not built in the compact model
        raise NotImplementedError("CompactRoutineGuard has no patch/minute encoder (replay path only)")

    def sac_modules(self) -> dict:
        """name -> module for the SAC SISA parts (sisa family): they take reset_parameters(), never reinit()."""
        if self.family != "sisa":
            return {}
        return {"hourslot_encoder": self.hourslot_encoder, "history_reader": self.history_reader}

    def own_init_modules(self) -> dict:
        """name -> module that takes its own reference init (``reset_parameters()``) instead of the recipe's
        ``reinit()``: the SAC modules (sisa) and the tf / mamba hour encoder + reader."""
        if self.family in SEQ_FAMILIES:
            return {"hourslot_encoder": self.hourslot_encoder, "history_reader": self.history_reader}
        return self.sac_modules()

    def set_attn_impl(self, impl: str) -> None:
        for m in self.sac_modules().values():
            m.set_attn_impl(impl)


def seq_block_kw(family: str, cfg: dict) -> dict:
    """HourSeqEncoder / HistorySeqReader block options of a tf / mamba preset."""
    if family == "tf":
        return {"n_head": int(cfg["n_head"]), "d_ff": int(cfg["d_ff"])}
    return {"mamba": {k: int(cfg[k]) for k in ("d_state", "headdim", "expand", "d_conv")}}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def select_v7_blocks(preset: str, ratio=(10, 10, 6), tol: float = 0.05, max_blocks: int = 12):
    """The v7-family block-count rule (pre-registered): integer (hour, history, refiner) blocks, each >= 1, whose
    total is within ``tol`` of BOTH the sisa preset of the same size and the nominal size (PARAM_TARGETS);
    among those the smallest L1 distance between the normalised block shares and v7's ``ratio``; ties -> hour
    block count equal to the sisa preset's hour_layers, then the smallest |total - sisa|, then more hour blocks.

    Counts are additive in the block counts (identical blocks), so n(a, b, c) = n(1, 1, 1) + per-block
    increments measured from four meta-device builds. Returns (best, candidates, sisa total)."""
    import torch

    base = preset_cfg(preset, "v7")
    hour_sisa = preset_cfg(preset, "sisa")["hour_layers"]
    nominal = PARAM_TARGETS[preset]

    def n_of(a, b, c):
        with torch.device("meta"):
            return count_params(CompactRoutineGuard("v7", dict(base, hour_blocks=a, history_blocks=b, refiner_blocks=c)))

    with torch.device("meta"):
        target = count_params(CompactRoutineGuard("sisa", preset_cfg(preset, "sisa"), attn_impl="torch"))
    n111 = n_of(1, 1, 1)
    inc = (n_of(2, 1, 1) - n111, n_of(1, 2, 1) - n111, n_of(1, 1, 2) - n111)
    rs = [r / sum(ratio) for r in ratio]
    cands = []
    for a in range(1, max_blocks + 1):
        for b in range(1, max_blocks + 1):
            for c in range(1, max_blocks + 1):
                n = n111 + (a - 1) * inc[0] + (b - 1) * inc[1] + (c - 1) * inc[2]
                if abs(n - target) <= tol * target and abs(n - nominal) <= tol * nominal:
                    t = a + b + c
                    dist = abs(a / t - rs[0]) + abs(b / t - rs[1]) + abs(c / t - rs[2])
                    cands.append({"blocks": (a, b, c), "total": n, "rel_sisa": n / target - 1,
                                  "rel_nominal": n / nominal - 1, "dist": dist})
    cands.sort(key=lambda r: (round(r["dist"], 9), r["blocks"][0] != hour_sisa, round(abs(r["rel_sisa"]), 9),
                              -r["blocks"][0]))
    if cands:
        a, b, c = cands[0]["blocks"]
        assert n_of(a, b, c) == cands[0]["total"]          # the additive count is exact
    return (cands[0] if cands else None), cands, target


def select_tf_d_ff(preset: str, step: int = 16, span: int = 256):
    """tf rule: sisa preset's d / n_head / layers, d_ff (multiple of ``step``) minimising |total - sisa total|;
    ties -> the smaller d_ff. Returns (d_ff, total, sisa total)."""
    import torch

    base, sisa_cfg = preset_cfg(preset, "tf"), preset_cfg(preset, "sisa")
    with torch.device("meta"):
        target = count_params(CompactRoutineGuard("sisa", sisa_cfg, attn_impl="torch"))
        best = None
        for dff in range(max(step, sisa_cfg["d_ff"] - span), sisa_cfg["d_ff"] + span + 1, step):
            n = count_params(CompactRoutineGuard("tf", dict(base, d_ff=dff)))
            if best is None or abs(n - target) < abs(best[1] - target):
                best = (dff, n)
    return best[0], best[1], target


def select_mamba_layers(preset: str, max_layers: int = 40):
    """mamba rule: total layers n minimising |total - sisa total| (each layer is identical, so the total depends on n
    only), within +-5 % of the sisa preset AND the nominal size; hour layers a = the integer in [1, n-1] whose share
    a/n is closest to the sisa preset's hour share (ties -> more hour layers). Returns ((a, n - a), total, sisa)."""
    import torch

    base, sisa_cfg = preset_cfg(preset, "mamba"), preset_cfg(preset, "sisa")
    share = sisa_cfg["hour_layers"] / (sisa_cfg["hour_layers"] + sisa_cfg["reader_layers"])
    nominal = PARAM_TARGETS[preset]
    with torch.device("meta"):
        target = count_params(CompactRoutineGuard("sisa", sisa_cfg, attn_impl="torch"))
        best = None
        for n in range(2, max_layers + 1):
            tot = count_params(CompactRoutineGuard("mamba", dict(base, hour_layers=1, reader_layers=n - 1)))
            if abs(tot - target) > .05 * target or abs(tot - nominal) > .05 * nominal:
                continue
            if best is None or abs(tot - target) < abs(best[1] - target):
                best = (n, tot)
    n, tot = best
    a = min(range(1, n), key=lambda a: (round(abs(a / n - share), 12), -a))
    return (a, n - a), tot, target

