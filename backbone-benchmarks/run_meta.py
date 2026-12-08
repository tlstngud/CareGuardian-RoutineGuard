"""Provenance block and sisa_sac diagnostics appended to result JSONs (v3 runs, 2026-10-26).

annotate(d, args, model) adds:
  meta     : argv, parsed args, python/torch/numpy versions, GPU name, sisa package path + source hash
  sac_diag : (sisa_sac only) per-layer magnitude of the three score terms on the last eval batch,
             so a run where the SSM term stayed ~0 (i.e. effectively FoX-NoPE) is visible afterwards.
"""
import hashlib, os, platform, sys

import numpy as np
import torch
import torch.nn.functional as F


def _sisa_info():
    try:
        import sisa
    except ImportError:
        return None
    root = os.path.dirname(sisa.__file__)
    h = hashlib.sha256()
    for name in ("modeling.py", "functional.py", "config.py"):
        p = os.path.join(root, name)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return {"file": sisa.__file__, "version": getattr(sisa, "__version__", None), "src_sha256": h.hexdigest()[:16]}


def meta(args):
    return {"argv": sys.argv, "args": {k: v for k, v in vars(args).items()},
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "sisa": _sisa_info()}


@torch.no_grad()
def sac_diag(model, max_q=256):
    from backbone_compare.sisa_sac_layer import SISASACLayer
    out = []
    for i, lyr in enumerate(m for m in model.modules() if isinstance(m, SISASACLayer)):
        x = getattr(lyr, "_last_in", None)
        if x is None:
            continue
        at = lyr.attn
        q, k, v, c, b, g, fg, _ = at._prepare(x.float())
        q, k, c, b = q.float(), k.float(), c.float(), b.float()
        L = q.shape[2]; s0 = max(0, L - max_q)                       # last max_q query rows vs all keys
        rows = torch.arange(s0, L, device=q.device); cols = torch.arange(L, device=q.device)
        causal = (cols[None, :] <= rows[:, None]).float()             # (M, L)
        n = causal.sum() * q.shape[0] * q.shape[1]
        content = (q[:, :, s0:] @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
        dg = (g[:, :, s0:, None] - g[:, :, None, :]).masked_fill(causal[None, None] == 0, 0.0)
        ssm = at.lam().view(1, -1, 1, 1) * torch.exp(dg) * (c[:, :, s0:] @ b.transpose(-1, -2))
        forget = fg[:, :, s0:, None] - fg[:, :, None, :]
        mean_abs = lambda t: float((t.abs() * causal).sum() / n)
        z = at._forget_logits(x.float())
        out.append({"layer": i, "eval_L": L,
                    "lambda": [round(float(t), 4) for t in at.lam()],
                    "W_C_fro": round(float(at.W_C.weight.norm()), 4), "W_B_fro": round(float(at.W_B.weight.norm()), 4),
                    "mean_abs_content": mean_abs(content), "mean_abs_ssm": mean_abs(ssm),
                    "mean_abs_forget": mean_abs(forget),
                    "forget_per_token": round(float(-F.logsigmoid(z).mean()), 5)})
    return out


def annotate(d, args, model):
    d["meta"] = meta(args)
    if str(getattr(args, "backbone", "")).startswith("sisa_sac"):
        d["sac_diag"] = sac_diag(model)
    return d
