"""Efficiency crossover — peak GPU memory vs sequence length (inference, no_grad, fp32).

Compares three token mixers at L = 1k .. 64k:
  transformer  — plain softmax attention                 O(L^2) memory
  sisa         — OUR SISA (sisa-experiment, augmented Q/K via SDPA)  ALSO O(L^2)  ← the honest point
  linear_ssm   — a diagonal gated linear recurrence (Mamba-style)    O(L) memory

Shows: attention (and our attention-form SISA) hit a memory WALL and OOM; a true LINEAR SSM
keeps running. i.e. the long-context efficiency win requires the LINEAR form we do NOT use.
"""
import torch, torch.nn as nn
from backbone_compare.sisa import SISALayer
from backbone_compare.transformer import TransformerLayer
from backbone_compare.common import precompute_rope_freqs

D, H, NL, B, DS, DFF = 256, 4, 4, 4, 16, 512
LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]


class LinearSSM(nn.Module):                       # diagonal gated recurrence, O(L) memory
    def __init__(self, d):
        super().__init__()
        self.inp = nn.Linear(d, d); self.a = nn.Linear(d, d); self.b = nn.Linear(d, d)
        self.c = nn.Linear(d, d); self.out = nn.Linear(d, d)

    def forward(self, x, cos=None, sin=None):
        xi = self.inp(x); A = torch.sigmoid(self.a(x)); Bp = self.b(x); Cp = self.c(x)
        Bsz, L, d = x.shape; h = torch.zeros(Bsz, d, device=x.device, dtype=x.dtype); ys = []
        for t in range(L):
            h = A[:, t] * h + Bp[:, t] * xi[:, t]
            ys.append(Cp[:, t] * h)
        return self.out(torch.stack(ys, 1))


def build(kind):
    if kind == "transformer": return nn.ModuleList([TransformerLayer(D, H, DFF) for _ in range(NL)])
    if kind == "sisa":        return nn.ModuleList([SISALayer(D, H, DS, DFF) for _ in range(NL)])
    return nn.ModuleList([LinearSSM(D) for _ in range(NL)])


def main():
    dev = torch.device("cuda")
    print(f"cfg: d={D} heads={H} layers={NL} batch={B} fp32 | GPU={torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB)", flush=True)
    print(f"{'L':>7} | {'transformer':>14} | {'sisa(our,attn)':>16} | {'linear_ssm':>14}")
    print("-" * 62)
    for L in LENGTHS:
        row = {}
        for kind in ["transformer", "sisa", "linear_ssm"]:
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                m = build(kind).to(dev).eval()
                cos, sin = precompute_rope_freqs(D // H, L)
                cos, sin = cos.to(dev), sin.to(dev)
                x = torch.randn(B, L, D, device=dev)
                with torch.no_grad():
                    for lyr in m:
                        x = lyr(x, cos, sin)
                row[kind] = f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB"
                del m, x, cos, sin
            except torch.cuda.OutOfMemoryError:
                row[kind] = "OOM"; torch.cuda.empty_cache()
            except Exception as e:
                row[kind] = f"ERR:{type(e).__name__}"; torch.cuda.empty_cache()
        print(f"{L:>7} | {row['transformer']:>14} | {row['sisa']:>16} | {row['linear_ssm']:>14}", flush=True)


if __name__ == "__main__":
    main()
