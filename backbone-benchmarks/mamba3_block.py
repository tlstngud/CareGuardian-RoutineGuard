"""Pure-PyTorch Mamba-2 / Mamba-3 (SISO) backbones — no CUDA kernels (seq<=512, ~1.7M params).

Mamba-3 (ICLR 2026, arXiv 2603.15569) mechanisms that matter for state-tracking / counting:
  - SELECTIVE (input-dependent) Delta, rotation angle theta, B, C            [selectivity]
  - COMPLEX diagonal state transition  a_t = alpha_t * e^{i*theta_t}         [rotational state-tracking]
    with magnitude alpha_t = exp(-Delta_t * exp(A_log))  (Delta->0 => alpha->1 => a non-leaky COUNTER)
  - exponential-TRAPEZOIDAL two-tap discretization  h_t = a_t h_{t-1} + gamma_t Bx_t + beta_t Bx_{t-1}
  - QK-style RMSNorm on B,C ; short causal conv ; SiLU gate

variant="mamba2" ablates Mamba-3's two novelties (controlled comparison, same code/size band):
  - NO complex rotation (real state, theta=0)   and   NO trapezoid (lambda=1, single tap).
  This recovers the Mamba-2 / SSD core recurrence  h_t = alpha_t h_{t-1} + Delta_t B_t x_t.
Omitted vs paper (both variants): MIMO (decode-latency only) and the exact RoPE-trick factorisation
(we run the equivalent direct scan). Mamba-3 reads state out as Re(<C,h>) with complex C.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone_compare.common import RMSNorm


class Mamba3Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, d_state: int = 32, expand: int = 2,
                 conv_width: int = 4, variant: str = "mamba3"):
        super().__init__()
        assert variant in ("mamba2", "mamba3")
        self.d = d_model; self.H = n_heads; self.di = expand * d_model
        assert self.di % n_heads == 0, "d_inner must divide n_heads"
        self.P = self.di // n_heads          # head dim
        self.N = d_state                     # (complex) state size per head
        self.variant = variant
        self.m3 = variant == "mamba3"
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.di, bias=False)   # -> (x_inner, z_gate)
        self.conv = nn.Conv1d(self.di, self.di, conv_width, groups=self.di, padding=conv_width - 1)
        self.dt_proj = nn.Linear(self.di, self.H)
        self.dt_bias = nn.Parameter(torch.full((self.H,), math.log(math.exp(0.1) - 1)))  # Delta~0.1 init
        self.A_log = nn.Parameter(torch.empty(self.H, self.N))
        self.B_proj = nn.Linear(self.di, self.H * self.N)
        cdim = 2 * self.N if self.m3 else self.N                      # complex C (m3) vs real C (m2)
        self.C_proj = nn.Linear(self.di, self.H * cdim)
        self.Bn = RMSNorm(self.N); self.Cn = RMSNorm(cdim)
        if self.m3:
            self.theta_proj = nn.Linear(self.di, self.H * self.N)     # selective rotation angle
            self.lam_proj = nn.Linear(self.di, self.H)               # trapezoidal lambda (data-dependent)
        self.out_proj = nn.Linear(self.di, d_model, bias=False)
        with torch.no_grad():
            self.A_log.copy_(torch.log(torch.empty(self.H, self.N).uniform_(1.0, 16.0)))  # Mamba A-init range
            if self.m3:
                self.theta_proj.weight.mul_(0.1)                     # start near no-rotation, let SGD grow it

    def forward(self, u: torch.Tensor, *args) -> torch.Tensor:      # u: [B, L, d]  (extra args ignored)
        B, L, _ = u.shape
        x = self.norm(u)
        xin, z = self.in_proj(x).chunk(2, dim=-1)
        xc = self.conv(xin.transpose(1, 2))[..., :L].transpose(1, 2)
        xin = F.silu(xc)

        dt = F.softplus(self.dt_proj(xin) + self.dt_bias)           # [B,L,H] > 0
        Bt = self.Bn(self.B_proj(xin).view(B, L, self.H, self.N))
        A = torch.exp(self.A_log)                                   # [H,N] > 0
        mag = torch.exp(-dt.unsqueeze(-1) * A)                      # [B,L,H,N] = alpha in (0,1)
        xh = xin.view(B, L, self.H, self.P)
        BxT = xh.unsqueeze(-1) * Bt.unsqueeze(-2)                   # [B,L,H,P,N]

        if self.m3:
            theta = self.theta_proj(xin).view(B, L, self.H, self.N)
            cos, sin = torch.cos(theta), torch.sin(theta)
            Cc = self.Cn(self.C_proj(xin).view(B, L, self.H, 2 * self.N))
            Cr, Ci = Cc[..., :self.N], Cc[..., self.N:]
            lam = torch.sigmoid(self.lam_proj(xin))
            gamma = (lam * dt).view(B, L, self.H, 1, 1)
            beta = ((1 - lam) * dt).unsqueeze(-1) * mag             # [B,L,H,N]
        else:                                                       # mamba2: real, single-tap
            Cr = self.Cn(self.C_proj(xin).view(B, L, self.H, self.N)); Ci = None
            gamma = dt.view(B, L, self.H, 1, 1)

        hr = xh.new_zeros(B, self.H, self.P, self.N)
        hi = xh.new_zeros(B, self.H, self.P, self.N)
        prev = torch.zeros_like(BxT[:, 0])
        ys = []
        for t in range(L):
            if self.m3:
                ar = (mag[:, t] * cos[:, t]).unsqueeze(-2); ai = (mag[:, t] * sin[:, t]).unsqueeze(-2)
                nhr = ar * hr - ai * hi; nhi = ar * hi + ai * hr
                inp = gamma[:, t] * BxT[:, t] + beta[:, t].unsqueeze(-2) * prev
                hr = nhr + inp; hi = nhi
                y = (Cr[:, t].unsqueeze(-2) * hr + Ci[:, t].unsqueeze(-2) * hi).sum(-1)
            else:
                hr = mag[:, t].unsqueeze(-2) * hr + gamma[:, t] * BxT[:, t]   # real single-tap recurrence
                y = (Cr[:, t].unsqueeze(-2) * hr).sum(-1)
            prev = BxT[:, t]
            ys.append(y)
        y = torch.stack(ys, 1).reshape(B, L, self.di)
        y = y * F.silu(z)
        return u + self.out_proj(y)
