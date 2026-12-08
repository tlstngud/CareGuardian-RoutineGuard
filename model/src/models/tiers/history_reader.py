"""Tier 3 (paper-2 final path) — HistorySISAReader.

Replaces v7's ``history_encoder`` + ``query_refiner`` with one causal stack of the
official SAC SISA blocks (``sisa.SISABlock`` from ext/sisa-sac, v0.1.0, imported
unchanged). Score per head, key j <= query i (NoPE):

    s_ij = q_i.k_j/sqrt(d_head) + lam*exp(g_i - g_j)*(C~_i.B~_j) + (F_i - F_j)

Token layout (T1, L = 90 + 3 + 1 = 94), already in time order:

    [90 history slot CLS: oldest day ... yesterday, each day h-1, h, h+1]
    [3 today slot CLS: h-1, h, h+1]
    [READ]                                   <- learned token, read out after the final RMSNorm

T2 (ablation) replaces the 3 today CLS with today's 180 minute tokens (L = 271).

Masks (M2, exact): the SAC attention takes no mask, so valid tokens are packed to the
front with a stable sort; padding then sits after READ and, by causality, READ never
sees it (the same semantics as v7's key_padding_mask). Readout index =
``valid.sum(1) - 1``.

Never use the trainers' ``reinit()`` on this module: it would set forget_proj.bias 4->0,
alpha_proj.bias -5->0, lambda_raw -1->0 and W_C 0->N(0,.02). Use ``reset_parameters()``.

``sisa`` is imported lazily inside ``__init__`` so that importing ``src.models`` keeps
working on Jetson / py<3.10 / torch<2.7 environments that do not have the package.
"""
from __future__ import annotations

import hashlib
import os

import torch
import torch.nn as nn

SISA_HASH_FILES = ("modeling.py", "functional.py", "config.py")
TODAY_TOKEN_MODES = ("slot", "minutes")   # T1, T2


def _import_sisa():
    """Import the official SAC package; fail loudly if ``sisa`` resolves to something else.

    Same guard as ``backbone_compare/sisa_sac_layer.py:_official``: running a script from inside
    ``backbone_compare/`` makes ``import sisa`` pick up ``backbone_compare/sisa.py`` instead.
    """
    import sisa  # noqa: WPS433 (lazy on purpose)

    if not (hasattr(sisa, "SISABlock") and hasattr(sisa, "SISAConfig") and hasattr(sisa, "SISAAttention")):
        raise ImportError(
            f"'import sisa' resolved to {getattr(sisa, '__file__', sisa)!r}, which is not the official SAC "
            "package (no SISABlock/SISAConfig); put <path-to-sisa-repo>/src (https://github.com/tlstngud/sisa) "
            "(in docker: /ext/sisa-sac/src) on PYTHONPATH ahead of backbone_compare/")
    return sisa


def sisa_provenance(sisa_mod=None) -> dict:
    """``sisa.__file__``, ``__version__`` and the sha256 of modeling.py + functional.py + config.py.

    ``sha256`` is the hash of the three files concatenated in that order, i.e. the same value as
    ``cat modeling.py functional.py config.py | sha256sum`` on the host.
    """
    sisa_mod = sisa_mod if sisa_mod is not None else _import_sisa()
    root = os.path.dirname(os.path.abspath(sisa_mod.__file__))
    cat = hashlib.sha256()
    per_file = {}
    for fn in SISA_HASH_FILES:
        with open(os.path.join(root, fn), "rb") as f:
            data = f.read()
        per_file[fn] = hashlib.sha256(data).hexdigest()
        cat.update(data)
    return {"file": os.path.abspath(sisa_mod.__file__), "version": getattr(sisa_mod, "__version__", None),
            "sha256": cat.hexdigest(), "sha256_files": per_file}


def today_day_type(day_type: torch.Tensor) -> torch.Tensor:
    """Weekday of today = weekday of the last history slot (index 89 = yesterday) + 1."""
    return (day_type[:, -1] + 1) % 7


class HistorySISAReader(nn.Module):
    """Causal SAC SISA reader over [history | today | READ] -> ``center_cls [B, d_model]``."""

    def __init__(
        self,
        in_dim: int = 1024,
        d_model: int = 1024,
        n_layer: int = 18,
        n_head: int = 16,
        d_ff: int = 2528,
        d_state: int = 32,
        attn_impl: str = "auto",
        use_day_offset: bool = False,
        day_offset_levels: int = 30,
        today_tokens: str = "slot",
        max_seq_len: int | None = None,
    ):
        super().__init__()
        if today_tokens not in TODAY_TOKEN_MODES:
            raise ValueError(f"today_tokens must be one of {TODAY_TOKEN_MODES}, got {today_tokens!r}")
        sisa = _import_sisa()
        from sisa.modeling import RMSNorm

        self.today_tokens = today_tokens
        self.use_day_offset = bool(use_day_offset)
        # One shared config object for every block, as in sisa.SISAModel (set_attn_impl mutates it).
        self.cfg = sisa.SISAConfig(
            vocab_size=1, d_model=d_model, n_layer=n_layer, n_head=n_head, d_ff=d_ff, d_state=d_state,
            max_seq_len=max_seq_len or (128 if today_tokens == "slot" else 512),   # informational only
            attn_impl=attn_impl,
        )
        self.in_proj = nn.Identity() if in_dim == d_model else nn.Linear(in_dim, d_model)
        self.slot_pos_embed = nn.Embedding(3, d_model)
        self.day_type_embed = nn.Embedding(7, d_model)
        self.role_embed = nn.Embedding(3, d_model)            # 0 history, 1 today, 2 READ
        self.day_offset_embed = nn.Embedding(day_offset_levels, d_model) if self.use_day_offset else None
        self.read_token = nn.Parameter(torch.zeros(d_model))
        self.layers = nn.ModuleList([sisa.SISABlock(self.cfg, i) for i in range(n_layer)])
        self.final_norm = RMSNorm(d_model, self.cfg.norm_eps)
        # plain attribute (not in state_dict): where the SAC code came from
        self.sisa_provenance = sisa_provenance(sisa)
        self.reset_parameters()

    # ------------------------------------------------------------------ init / backend
    @torch.no_grad()
    def reset_parameters(self) -> None:
        """SAC init for every block (W_C=0, alpha_b=-5, forget_b=4, lambda_raw=-1, theta std .01,
        norms 1, other weights N(0, init_std)) plus the reader's own embeddings / READ / final norm."""
        std = self.cfg.init_std
        for layer in self.layers:
            layer.reset_parameters()
        nn.init.ones_(self.final_norm.weight)
        for emb in (self.slot_pos_embed, self.day_type_embed, self.role_embed, self.day_offset_embed):
            if emb is not None:
                nn.init.normal_(emb.weight, std=std)
        nn.init.normal_(self.read_token, std=std)
        if isinstance(self.in_proj, nn.Linear):
            nn.init.normal_(self.in_proj.weight, std=std)
            nn.init.zeros_(self.in_proj.bias)

    def set_attn_impl(self, impl: str) -> None:
        """Switch the attention implementation of every block (they share ``self.cfg``)."""
        self.cfg.replace(attn_impl=impl)        # validates (raises on a bad shape for triton*)
        self.cfg.attn_impl = impl

    @property
    def attn_impl(self) -> str:
        return self.cfg.attn_impl

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        hist: torch.Tensor,               # [B, 90, in_dim]  history slot CLS (oldest -> yesterday)
        slot_pos: torch.Tensor,           # [B, 90] long {0,1,2}
        day_type: torch.Tensor,           # [B, 90] long 0..6
        hist_mask: torch.Tensor | None,   # [B, 90] 1 = valid
        today: torch.Tensor,              # [B, Lt, in_dim]  Lt = 3 (slot CLS) or 180 (minutes)
        today_valid: torch.Tensor,        # [B, Lt] bool
        day_offset: torch.Tensor | None = None,   # [B, 90] long, non-decreasing
        return_hidden: bool = False,
    ):
        B, Lh, _ = hist.shape
        Lt = today.size(1)
        dev = hist.device
        if day_offset is not None and Lh > 1 and bool((day_offset[:, 1:] < day_offset[:, :-1]).any()):
            raise ValueError("history slots must be ordered oldest -> newest (day_offset non-decreasing); "
                             "the causal reader would otherwise apply its forget/decay bias to the wrong end")
        role = self.role_embed.weight

        h = self.in_proj(hist) + self.slot_pos_embed(slot_pos) + self.day_type_embed(day_type) + role[0]
        if self.day_offset_embed is not None:
            if day_offset is None:
                raise ValueError("use_day_offset=True needs day_offset")
            h = h + self.day_offset_embed(day_offset)

        t_pos = (torch.arange(Lt, device=dev) * 3 // Lt).unsqueeze(0).expand(B, -1)   # Lt=3 -> 0,1,2; 180 -> i//60
        t_dt = today_day_type(day_type).unsqueeze(1).expand(-1, Lt)
        t = self.in_proj(today) + self.slot_pos_embed(t_pos) + self.day_type_embed(t_dt) + role[1]
        r = (self.read_token + role[2]).view(1, 1, -1).expand(B, 1, -1)
        dt = torch.promote_types(h.dtype, t.dtype)
        x = torch.cat([h.to(dt), t.to(dt), r.to(dt)], dim=1)                          # [B, Lh+Lt+1, d]

        hv = (torch.ones(B, Lh, dtype=torch.bool, device=dev) if hist_mask is None else hist_mask.bool())
        valid = torch.cat([hv, today_valid.to(device=dev).bool(),
                           torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        # M2 compaction: stable sort puts valid tokens first, in their original (time) order.
        order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
        x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))

        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)

        read_idx = valid.sum(1) - 1
        center_cls = x[torch.arange(B, device=dev), read_idx]
        if return_hidden:
            return center_cls, x, order, read_idx
        return center_cls
