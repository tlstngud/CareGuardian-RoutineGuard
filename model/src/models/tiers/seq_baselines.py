"""Compact baselines (paper-2, 2026-10-27 amendment 2): Transformer and Mamba-2 at the budget of the all-SISA
compact model, in the SAME skeleton as ``HourSISAEncoder`` / ``HistorySISAReader`` -- only the sequence-mixing
block differs (token layout, M2 compaction, READ readout, scatter-back, embeddings and heads are identical):

    HourSeqEncoder    [valid minutes | HOUR_READ | padding]               L = 61, causal
    HistorySeqReader  [90 history slot CLS | 3 today slot CLS | READ]     L = 94, causal (T1 only)

Blocks (pre-norm; the residual stream stays in the parameter dtype, as in the SISA modules):

  tf     x + W_O SDPA_causal(RoPE(W_Q h), RoPE(W_K h), W_V h),  then  x + SwiGLU(RMSNorm x)     (Llama-style)
         RoPE base 10000, interleaved pairs (backbone_compare/transformer.py), on the compacted position index.
         Init: every linear N(0, .02), norms 1 (the init_std of the SAC shell).
  mamba  x + Mamba2(RMSNorm x)  (Mamba-2 / SSD, Dao & Gu 2024), the reference mamba_ssm ``Mamba2`` defaults:
         d_state 128, headdim 64, expand 2, d_conv 4, ngroups 1, conv bias, no linear bias, D skip, gated
         RMSNorm (norm_before_gate=False, eps 1e-5); no MLP (the reference Mamba-2 LM stacks mixers only).
         Init: mamba_ssm's (dt log-uniform in [1e-3, 0.1] through an inverse-softplus bias, floor 1e-4;
         A = -U[1, 16]; D = 1; default nn.Linear / nn.Conv1d init; out_proj kaiming-uniform / sqrt(n_layer) as
         ``MambaLMHeadModel._init_weights`` with one residual per layer).
         The SSD recurrence  h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t^T,  y_t = C_t h_t + D x_t  is evaluated in
         its exact quadratic (attention-like) dual form (``ssd_quadratic``): every sequence here is <= 94 tokens,
         shorter than mamba_ssm's 256-token chunk, so its chunked kernel would do this same single-chunk
         computation. Plain PyTorch (mamba_ssm is not installed in the frozen sisa_t37 env): numerically the
         reference model, but not its fused kernels -- speed numbers for this family are unfused.

Neither module holds SAC SISA blocks; both take ``reset_parameters()`` (their reference init) and never the
trainers' ``reinit()`` (it would zero Mamba's A_log / dt_bias / D).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_KINDS = ("tf", "mamba")
INIT_STD = 0.02                                  # = sisa.SISAConfig.init_std
MAMBA2_DEFAULTS = dict(d_state=128, headdim=64, expand=2, d_conv=4, ngroups=1)
NORM_EPS = {"tf": 1e-6, "mamba": 1e-5}           # SAC / Llama RMSNorm eps; mamba_ssm RMSNorm eps


class RMSNorm(nn.Module):
    """RMSNorm computed in float32; output in the input's dtype (identical to sisa.modeling.RMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return ((x.float() * norm) * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    """``w_down(silu(w_gate x) * w_up x)``, no biases (identical to sisa.modeling.SwiGLU)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------------------------- Transformer
def rope_tables(d_head: int, max_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
    ang = torch.outer(torch.arange(max_len).float(), freqs)               # [max_len, d_head/2]
    return ang.cos(), ang.sin()


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair rotation of ``t`` [B, H, L, d_head] (backbone_compare/common.py:apply_rotary_emb)."""
    t1, t2 = t[..., 0::2], t[..., 1::2]
    out = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1).flatten(-2)
    return out.to(t.dtype)


class TFBlock(nn.Module):
    """``x + W_O attn(RoPE q, RoPE k, v)`` (causal) then ``x + SwiGLU(ffn_norm x)``."""

    def __init__(self, d_model: int, n_head: int, d_ff: int, norm_eps: float = 1e-6):
        super().__init__()
        if d_model % n_head:
            raise ValueError(f"d_model {d_model} not divisible by n_head {n_head}")
        self.n_head, self.d_head = n_head, d_model // n_head
        self.attn_norm = RMSNorm(d_model, norm_eps)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.ffn_norm = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLU(d_model, d_ff)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=INIT_STD)
        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.ffn_norm.weight)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_head, self.d_head
        h = self.attn_norm(x)
        q = self.W_Q(h).view(B, L, H, dh).transpose(1, 2)
        k = self.W_K(h).view(B, L, H, dh).transpose(1, 2)
        v = self.W_V(h).view(B, L, H, dh).transpose(1, 2)
        q, k = apply_rope(q, cos[:L], sin[:L]), apply_rope(k, cos[:L], sin[:L])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.W_O(y.transpose(1, 2).reshape(B, L, D))
        return x + self.ffn(self.ffn_norm(x))


# ---------------------------------------------------------------------------------------------- Mamba-2
def ssd_quadratic(x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Exact SSD (Mamba-2) scan in its quadratic dual form, without the D skip.

    x [b, l, h, p], dt [b, l, h] (after softplus), A [h] (< 0), B / C [b, l, g, n] (h % g == 0) ->
    y [b, l, h, p] with  y_i = sum_{j <= i} exp(sum_{k=j+1..i} dt_k A) (C_i . B_j) dt_j x_j.
    Decay terms in float32; the two contractions run in the ambient (autocast) dtype."""
    b, l, h, p = x.shape
    g = B.shape[2]
    a = (dt.float() * A.float()).transpose(1, 2)                          # [b, h, l]  log-decay per step (<= 0)
    cs = torch.cumsum(a, dim=-1)
    seg = cs.unsqueeze(-1) - cs.unsqueeze(-2)                             # [b, h, i, j] = sum_{k=j+1..i} a_k
    causal = torch.ones(l, l, dtype=torch.bool, device=x.device).tril()
    decay = torch.exp(seg.masked_fill(~causal, float("-inf")))            # 0 above the diagonal
    cb = torch.einsum("bign,bjgn->bgij", C, B)                            # [b, g, i, j]
    if g != h:
        cb = cb.repeat_interleave(h // g, dim=1)
    m = cb.float() * decay
    xdt = x * dt.unsqueeze(-1).to(x.dtype)
    return torch.einsum("bhij,bjhp->bihp", m.to(xdt.dtype), xdt)


def ssd_recurrent(x, dt, A, B, C):
    """Reference sequential scan of the same recurrence (tests only)."""
    b, l, h, p = x.shape
    g, n = B.shape[2], B.shape[3]
    rep = h // g
    Bh, Ch = B.repeat_interleave(rep, dim=2), C.repeat_interleave(rep, dim=2)   # [b, l, h, n]
    state = x.new_zeros(b, h, p, n)
    ys = []
    for t in range(l):
        state = torch.exp(dt[:, t] * A).view(b, h, 1, 1) * state \
            + (dt[:, t].view(b, h, 1, 1) * x[:, t].unsqueeze(-1) * Bh[:, t].unsqueeze(-2))
        ys.append((state * Ch[:, t].unsqueeze(-2)).sum(-1))
    return torch.stack(ys, dim=1)


class GatedRMSNorm(nn.Module):
    """mamba_ssm RMSNormGated(norm_before_gate=False, group_size = d / ngroups): rmsnorm(x * silu(z)) * w."""

    def __init__(self, dim: int, eps: float = 1e-5, group_size: int | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.group_size = group_size or dim

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float() * F.silu(z.float())
        shp = y.shape
        y = y.view(*shp[:-1], shp[-1] // self.group_size, self.group_size)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y.view(shp) * self.weight.float()).to(dtype)


class Mamba2Mixer(nn.Module):
    """mamba_ssm ``Mamba2`` (non-fused path), SSD evaluated by ``ssd_quadratic``."""

    def __init__(self, d_model: int, d_state: int = 128, headdim: int = 64, expand: int = 2, d_conv: int = 4,
                 ngroups: int = 1, dt_min: float = 1e-3, dt_max: float = 0.1, dt_init_floor: float = 1e-4,
                 A_init_range=(1.0, 16.0)):
        super().__init__()
        self.d_model, self.d_state, self.headdim, self.ngroups = d_model, d_state, headdim, ngroups
        self.d_inner = expand * d_model
        if self.d_inner % headdim:
            raise ValueError(f"d_inner {self.d_inner} not divisible by headdim {headdim}")
        self.nheads = self.d_inner // headdim
        if self.nheads % ngroups:
            raise ValueError("nheads must be divisible by ngroups")
        self.dt_min, self.dt_max, self.dt_init_floor, self.A_init_range = dt_min, dt_max, dt_init_floor, A_init_range
        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads           # [z, x, B, C, dt]
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)
        self.conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=d_conv, groups=self.conv_dim,
                                padding=d_conv - 1, bias=True)
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))
        self.A_log = nn.Parameter(torch.empty(self.nheads))
        self.D = nn.Parameter(torch.empty(self.nheads))
        self.norm = GatedRMSNorm(self.d_inner, eps=1e-5, group_size=self.d_inner // ngroups)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, n_layer: int = 1) -> None:
        self.in_proj.reset_parameters()
        self.conv1d.reset_parameters()
        dt = torch.exp(torch.rand(self.nheads) * (math.log(self.dt_max) - math.log(self.dt_min))
                       + math.log(self.dt_min)).clamp(min=self.dt_init_floor)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))                     # inverse softplus
        self.A_log.copy_(torch.log(torch.empty(self.nheads).uniform_(*self.A_init_range)))
        self.D.fill_(1.0)
        nn.init.ones_(self.norm.weight)
        nn.init.kaiming_uniform_(self.out_proj.weight, a=math.sqrt(5))
        self.out_proj.weight.div_(math.sqrt(n_layer))                             # one residual per layer

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, l, _ = u.shape
        zxbcdt = self.in_proj(u)
        z, xbc, dt = torch.split(zxbcdt, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :l].transpose(1, 2))   # causal depthwise conv
        x, Bm, Cm = torch.split(xbc, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias.float())                       # [b, l, h]
        A = -torch.exp(self.A_log.float())
        xh = x.reshape(b, l, self.nheads, self.headdim)
        y = ssd_quadratic(xh, dt, A, Bm.reshape(b, l, self.ngroups, self.d_state),
                          Cm.reshape(b, l, self.ngroups, self.d_state))
        y = y + xh * self.D.view(1, 1, -1, 1).to(xh.dtype)
        y = self.norm(y.reshape(b, l, self.d_inner), z)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    """``x + Mamba2(RMSNorm x)`` (mamba_ssm Block, no MLP)."""

    def __init__(self, d_model: int, norm_eps: float = 1e-5, **mixer_kw):
        super().__init__()
        self.norm = RMSNorm(d_model, norm_eps)
        self.mixer = Mamba2Mixer(d_model, **mixer_kw)

    @torch.no_grad()
    def reset_parameters(self, n_layer: int = 1) -> None:
        nn.init.ones_(self.norm.weight)
        self.mixer.reset_parameters(n_layer)

    def forward(self, x: torch.Tensor, cos=None, sin=None) -> torch.Tensor:
        return x + self.mixer(self.norm(x))


# ---------------------------------------------------------------------------------------------- shared stack
class _SeqStack(nn.Module):
    """Common parts of HourSeqEncoder / HistorySeqReader: ``layers`` + ``final_norm`` (+ RoPE tables for tf)."""

    def _build_stack(self, kind: str, d_model: int, n_layer: int, n_head: int | None, d_ff: int | None,
                     mamba: dict | None, max_len: int) -> None:
        if kind not in SEQ_KINDS:
            raise ValueError(f"kind must be one of {SEQ_KINDS}, got {kind!r}")
        self.kind, self.d_model, self.n_layer = kind, d_model, n_layer
        eps = NORM_EPS[kind]
        if kind == "tf":
            self.layers = nn.ModuleList([TFBlock(d_model, int(n_head), int(d_ff), eps) for _ in range(n_layer)])
            cos, sin = rope_tables(d_model // int(n_head), max_len)
        else:
            mk = dict(MAMBA2_DEFAULTS, **(mamba or {}))
            self.mamba_cfg = mk
            self.layers = nn.ModuleList([MambaBlock(d_model, eps, **mk) for _ in range(n_layer)])
            cos = sin = torch.zeros(1, 1)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.final_norm = RMSNorm(d_model, eps)

    @torch.no_grad()
    def _reset_stack(self) -> None:
        for layer in self.layers:
            if self.kind == "tf":
                layer.reset_parameters()
            else:
                layer.reset_parameters(n_layer=len(self.layers))
        nn.init.ones_(self.final_norm.weight)

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x)


class HourSeqEncoder(_SeqStack):
    """Drop-in for ``HourSISAEncoder`` (same interface and token layout) with tf / mamba blocks."""

    def __init__(self, kind: str, in_dim: int = 256, d_model: int = 256, n_layer: int = 4, n_head: int | None = None,
                 d_ff: int | None = None, mamba: dict | None = None, n_minutes: int = 60):
        super().__init__()
        self.n_minutes = int(n_minutes)
        self._build_stack(kind, d_model, n_layer, n_head, d_ff, mamba, max_len=self.n_minutes + 1)
        self.in_proj = nn.Identity() if in_dim == d_model else nn.Linear(in_dim, d_model)
        self.read_token = nn.Parameter(torch.zeros(d_model))
        self.out_dim = d_model
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self._reset_stack()
        nn.init.normal_(self.read_token, std=INIT_STD)
        if isinstance(self.in_proj, nn.Linear):
            nn.init.normal_(self.in_proj.weight, std=INIT_STD)
            nn.init.zeros_(self.in_proj.bias)

    def forward(self, minute_embeds: torch.Tensor, minute_mask: torch.Tensor | None = None,
                return_hidden: bool = False):
        """minute_embeds [B', 60, in_dim] + minute_mask [B', 60] (1 = valid) | None ->
        slot_embed [B', d], slot_minutes [B', 60, d]   (same computation graph as HourSISAEncoder.forward)."""
        Bp, L, _ = minute_embeds.shape
        dev = minute_embeds.device
        x = self.in_proj(minute_embeds).to(self.read_token.dtype)
        r = self.read_token.view(1, 1, -1).expand(Bp, 1, -1).to(x.dtype)
        x = torch.cat([x, r], dim=1)                                        # [B', L+1, d], READ at index L
        if minute_mask is None:
            order = None
            read_idx = torch.full((Bp,), L, dtype=torch.long, device=dev)
        else:
            valid_m = minute_mask.to(device=dev) > 0
            valid = torch.cat([valid_m, torch.ones(Bp, 1, dtype=torch.bool, device=dev)], dim=1)
            order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
            x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            read_idx = valid.sum(1) - 1

        x = self._run(x)

        slot_embed = x[torch.arange(Bp, device=dev), read_idx]
        if order is None:
            slot_minutes = x[:, :L]
        else:
            inv = torch.empty_like(order).scatter_(1, order, torch.arange(L + 1, device=dev).expand(Bp, -1))
            back = x.gather(1, inv.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            slot_minutes = back[:, :L] * valid_m.unsqueeze(-1).to(x.dtype)
            keep = valid_m.any(dim=1).to(x.dtype)
            slot_embed = slot_embed * keep.unsqueeze(-1)
            slot_minutes = slot_minutes * keep.view(-1, 1, 1)
        if return_hidden:
            return slot_embed, slot_minutes, x, order, read_idx
        return slot_embed, slot_minutes


class HistorySeqReader(_SeqStack):
    """Drop-in for ``HistorySISAReader`` (T1 token layout, same embeddings / readout) with tf / mamba blocks."""

    def __init__(self, kind: str, in_dim: int = 256, d_model: int = 256, n_layer: int = 7, n_head: int | None = None,
                 d_ff: int | None = None, mamba: dict | None = None, max_seq_len: int = 128):
        super().__init__()
        self.today_tokens = "slot"                       # T1 (forward_slot reads this attribute)
        self.use_day_offset = False
        self._build_stack(kind, d_model, n_layer, n_head, d_ff, mamba, max_len=max_seq_len)
        self.in_proj = nn.Identity() if in_dim == d_model else nn.Linear(in_dim, d_model)
        self.slot_pos_embed = nn.Embedding(3, d_model)
        self.day_type_embed = nn.Embedding(7, d_model)
        self.role_embed = nn.Embedding(3, d_model)            # 0 history, 1 today, 2 READ
        self.read_token = nn.Parameter(torch.zeros(d_model))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self._reset_stack()
        for emb in (self.slot_pos_embed, self.day_type_embed, self.role_embed):
            nn.init.normal_(emb.weight, std=INIT_STD)
        nn.init.normal_(self.read_token, std=INIT_STD)
        if isinstance(self.in_proj, nn.Linear):
            nn.init.normal_(self.in_proj.weight, std=INIT_STD)
            nn.init.zeros_(self.in_proj.bias)

    def forward(self, hist, slot_pos, day_type, hist_mask, today, today_valid, day_offset=None,
                return_hidden: bool = False):
        """Same inputs / readout as ``HistorySISAReader.forward`` (T1)."""
        from src.models.tiers.history_reader import today_day_type

        B, Lh, _ = hist.shape
        Lt = today.size(1)
        dev = hist.device
        if day_offset is not None and Lh > 1 and bool((day_offset[:, 1:] < day_offset[:, :-1]).any()):
            raise ValueError("history slots must be ordered oldest -> newest (day_offset non-decreasing)")
        role = self.role_embed.weight
        h = self.in_proj(hist) + self.slot_pos_embed(slot_pos) + self.day_type_embed(day_type) + role[0]
        t_pos = (torch.arange(Lt, device=dev) * 3 // Lt).unsqueeze(0).expand(B, -1)
        t_dt = today_day_type(day_type).unsqueeze(1).expand(-1, Lt)
        t = self.in_proj(today) + self.slot_pos_embed(t_pos) + self.day_type_embed(t_dt) + role[1]
        r = (self.read_token + role[2]).view(1, 1, -1).expand(B, 1, -1)
        dt = torch.promote_types(h.dtype, t.dtype)
        x = torch.cat([h.to(dt), t.to(dt), r.to(dt)], dim=1)

        hv = (torch.ones(B, Lh, dtype=torch.bool, device=dev) if hist_mask is None else hist_mask.bool())
        valid = torch.cat([hv, today_valid.to(device=dev).bool(),
                           torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
        x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))

        x = self._run(x)

        read_idx = valid.sum(1) - 1
        center_cls = x[torch.arange(B, device=dev), read_idx]
        if return_hidden:
            return center_cls, x, order, read_idx
        return center_cls
