"""Official SAC SISA attention as a backbone_compare layer ("sisa_sac").

The attention sublayer is ``sisa.SISAAttention`` from the official package
(ext/sisa-sac/src/sisa, distribution ``sisa-attention`` 0.1.0), used unchanged:
NoPE q.k + lam*exp(g_i-g_j)*C~_i.B~_j + (F_i-F_j), W_C=0 init, causal only.

Only the block shell is written here, and it is the SAME shell as
TransformerLayer / SISALayer (pre-norm RMSNorm -> attn -> +res, RMSNorm -> SwiGLU -> +res,
both from backbone_compare.common), so across backbones only the attention sublayer differs.
SISAAttention itself contains no norm, no FFN and no residual, so nothing is doubled.

cos/sin are accepted for interface parity with SISALayer/TransformerLayer and ignored (NoPE).
"""
import torch.nn as nn

from backbone_compare.common import RMSNorm, SwiGLU


def _official():
    # NOTE: top-level "sisa" must resolve to ext/sisa-sac/src/sisa, not to backbone_compare/sisa.py
    # (which is what you get if a script is run from inside backbone_compare/). Fail loudly.
    import sisa
    if not hasattr(sisa, "SISAAttention"):
        raise ImportError(f"'import sisa' resolved to {getattr(sisa, '__file__', sisa)}; "
                          "put <path-to-sisa-repo>/src (https://github.com/tlstngud/sisa) on PYTHONPATH")
    from sisa import SISAAttention, SISAConfig
    return SISAConfig, SISAAttention


class SISASACLayer(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_state: int, d_ff: int, layer_idx: int = 0,
                 attn_impl: str = "torch", max_len: int = 2048, no_ssm: bool = False):
        super().__init__()
        SISAConfig, SISAAttention = _official()
        # init fields left at the paper defaults: init_std=0.02, theta_init_std=0.01, decay_bias_init=-5,
        # forget_bias_init=4, lambda_raw_init=-1, zero_init_c=True. vocab_size/n_layer/max_seq_len are
        # unused by SISAAttention (validation only / informational).
        self.sac_config = SISAConfig(vocab_size=1, d_model=d_model, n_layer=1, n_head=n_head, d_ff=d_ff,
                                     d_state=d_state, max_seq_len=max_len, attn_impl=attn_impl)
        self.attn_norm = RMSNorm(d_model)
        self.attn = SISAAttention(self.sac_config, layer_idx)   # official init applied in its constructor
        if no_ssm:   # ablation "sisa_sac_nossm": C = 0 forever, so the SSM term vanishes (FoX, NoPE)
            self.attn.W_C.weight.data.zero_(); self.attn.W_C.weight.requires_grad_(False)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos=None, sin=None):   # x: (B, L, D) -> (B, L, D); causal; cos/sin ignored
        xn = self.attn_norm(x)
        if not self.training:                   # keep the last eval batch (8 rows) for run_meta.sac_diag
            self._last_in = xn[:8].detach()
        x = x + self.attn(xn)
        return x + self.ffn(self.ffn_norm(x))
