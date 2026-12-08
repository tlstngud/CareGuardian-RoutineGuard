"""CPU tests for the compact tf / mamba baselines (src/models/tiers/seq_baselines.py, amendment 2 of the compact design).

    python tests/test_seq_baselines.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import ft_common as ftc  # noqa: E402
from src.models import factory  # noqa: E402
from src.models.compact import (COMPACT_PARAM_COUNTS, COMPACT_PRESETS, PARAM_TARGETS, CompactRoutineGuard,  # noqa: E402
                                count_params, preset_cfg, select_mamba_layers, select_tf_d_ff)
from src.models.tiers.seq_baselines import (HistorySeqReader, HourSeqEncoder, Mamba2Mixer, TFBlock,  # noqa: E402
                                            rope_tables, ssd_quadratic, ssd_recurrent)

sys.path.insert(0, str(ROOT / "tests"))
from test_compact import _args, compact, minutes, replay_inputs, trainer_reinit  # noqa: E402

KINDS = ("tf", "mamba")
D = 128
TINY = {"tf": dict(n_head=2, d_ff=256), "mamba": dict(mamba=dict(d_state=16, headdim=64, expand=2, d_conv=4))}


def tiny_hour(kind, seed=0):
    torch.manual_seed(seed)
    return HourSeqEncoder(kind, in_dim=D, d_model=D, n_layer=2, **TINY[kind]).eval()


def tiny_reader(kind, seed=0):
    torch.manual_seed(seed)
    return HistorySeqReader(kind, in_dim=D, d_model=D, n_layer=2, **TINY[kind]).eval()


def reader_inputs(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = replay_inputs(B, seed)
    return dict(hist=torch.randn(B, 90, D, generator=g), slot_pos=r["slot_pos"], day_type=r["day_type"],
                hist_mask=torch.ones(B, 90), today=torch.randn(B, 3, D, generator=g),
                today_valid=torch.ones(B, 3, dtype=torch.bool), day_offset=r["day_offset"])


# ---------------------------------------------------------------------------------------------- presets
def test_preset_param_counts_and_rules():
    for p in ("S10", "S5"):
        sisa = COMPACT_PARAM_COUNTS[p]["sisa"]
        for f in KINDS:
            n = count_params(compact(p, f))
            assert n == COMPACT_PARAM_COUNTS[p][f], (p, f, n)
            assert abs(n / sisa - 1) <= 0.05 and abs(n / PARAM_TARGETS[p] - 1) <= 0.05, (p, f, n)
        dff, n, _ = select_tf_d_ff(p)
        assert dff == COMPACT_PRESETS[p]["tf"]["d_ff"] and n == COMPACT_PARAM_COUNTS[p]["tf"]
        (a, b), n, _ = select_mamba_layers(p)
        assert (a, b) == (COMPACT_PRESETS[p]["mamba"]["hour_layers"], COMPACT_PRESETS[p]["mamba"]["reader_layers"])
        assert n == COMPACT_PARAM_COUNTS[p]["mamba"]
        tf, sc = preset_cfg(p, "tf"), preset_cfg(p, "sisa")
        assert all(tf[k] == sc[k] for k in ("d_model", "n_head", "hour_layers", "reader_layers"))


# ---------------------------------------------------------------------------------------------- SSD
def test_ssd_quadratic_equals_recurrence():
    g = torch.Generator().manual_seed(0)
    for heads, groups in ((4, 1), (4, 2)):
        b, l, p, n = 2, 37, 8, 6
        x = torch.randn(b, l, heads, p, generator=g, dtype=torch.float64)
        dt = torch.nn.functional.softplus(torch.randn(b, l, heads, generator=g, dtype=torch.float64))
        A = -torch.empty(heads, dtype=torch.float64).uniform_(1, 16, generator=g)
        B = torch.randn(b, l, groups, n, generator=g, dtype=torch.float64)
        C = torch.randn(b, l, groups, n, generator=g, dtype=torch.float64)
        yq, yr = ssd_quadratic(x, dt, A, B, C), ssd_recurrent(x, dt, A, B, C)
        assert yq.dtype == torch.float64 or yq.dtype == torch.float32
        err = float((yq.double() - yr).abs().max() / yr.abs().max())
        assert err < 1e-6, err


def test_mamba_init_matches_reference():
    torch.manual_seed(0)
    m = Mamba2Mixer(256)
    assert m.nheads == 8 and m.d_state == 128 and m.in_proj.weight.shape == (2 * 512 + 2 * 128 + 8, 256)
    assert m.in_proj.bias is None and m.out_proj.bias is None and m.conv1d.bias is not None
    dt = torch.nn.functional.softplus(m.dt_bias)
    assert float(dt.min()) >= 1e-4 - 1e-9 and float(dt.max()) <= 0.1 + 1e-6
    A = torch.exp(m.A_log)
    assert float(A.min()) >= 1.0 and float(A.max()) <= 16.0 and torch.all(m.D == 1)
    m.reset_parameters(n_layer=4)                                     # out_proj kaiming_uniform(a=sqrt 5) / sqrt(4)
    bound = 1 / math.sqrt(512) / 2
    assert float(m.out_proj.weight.abs().max()) <= bound + 1e-7 and float(m.out_proj.weight.abs().max()) > 0.9 * bound


def test_blocks_are_causal():
    torch.manual_seed(0)
    cos, sin = rope_tables(64, 64)
    blocks = {"tf": TFBlock(D, 2, 256).eval(), "mamba": Mamba2Mixer(D, d_state=16).eval()}
    x = torch.randn(2, 40, D)
    x2 = x.clone(); x2[:, 25:] = torch.randn(2, 15, D) * 50
    for k, blk in blocks.items():
        with torch.no_grad():
            y1 = blk(x, cos, sin) if k == "tf" else blk(x)
            y2 = blk(x2, cos, sin) if k == "tf" else blk(x2)
        assert torch.allclose(y1[:, :25], y2[:, :25], atol=1e-5), (k, float((y1[:, :25] - y2[:, :25]).abs().max()))
        assert not torch.allclose(y1[:, 25:], y2[:, 25:])


# ---------------------------------------------------------------------------------------------- hour encoder
def test_hour_encoder_masks_exact():
    for k in KINDS:
        h = tiny_hour(k)
        x = minutes(d=D)
        with torch.no_grad():
            e0, s0 = h(x, None)
            e1, s1 = h(x, torch.ones(3, 60))
        assert torch.allclose(e0, e1, atol=1e-6) and torch.allclose(s0, s1, atol=1e-6), k
        m = torch.ones(3, 60); m[0, 30:] = 0; m[1, ::2] = 0; m[2, :5] = 0
        x2 = x.clone(); x2[m == 0] = 1e3 * torch.randn(int((m == 0).sum()), D)
        with torch.no_grad():
            e1, s1 = h(x, m)
            e2, s2 = h(x2, m)
        assert torch.equal(e1, e2) and torch.equal(s1, s2), f"{k}: padded minute content leaked"
        assert torch.all(s1[m == 0] == 0)
        with torch.no_grad():                                         # masking == dropping (scatter-back order)
            for b in range(3):
                idx = torch.nonzero(m[b] > 0).squeeze(-1)
                seq = torch.cat([h.in_proj(x[b:b + 1, idx]), h.read_token.view(1, 1, -1)], 1)
                seq = h._run(seq)
                assert torch.allclose(s1[b, idx], seq[0, :-1], atol=1e-5), (k, b)
                assert torch.allclose(e1[b], seq[0, -1], atol=1e-5), (k, b)
        m = torch.ones(3, 60); m[0] = 0                               # all-invalid hour -> zeros, finite grads
        with torch.no_grad():
            e, s = h(x, m)
        assert torch.all(e[0] == 0) and torch.all(s[0] == 0) and torch.isfinite(e).all()
        hb = tiny_hour(k).train()
        xg = x.clone().requires_grad_(True)
        e, s = hb(xg, m)
        (e.sum() + s.sum()).backward()
        assert torch.isfinite(xg.grad).all() and torch.all(xg.grad[0] == 0), k


def test_hour_encoder_order_matters():
    for k in KINDS:
        h = tiny_hour(k)
        x = minutes(d=D)
        with torch.no_grad():
            e1, _ = h(x)
            e2, _ = h(x.flip(1))
        assert not torch.allclose(e1, e2, atol=1e-4), k


# ---------------------------------------------------------------------------------------------- reader
def test_reader_masks_exact():
    for k in KINDS:
        r = tiny_reader(k)
        inp = reader_inputs()
        inp["hist_mask"][0, :30] = 0
        inp["today_valid"][1, 0] = False
        inp2 = dict(inp)
        inp2["hist"] = inp["hist"].clone(); inp2["hist"][0, :30] = 1e3
        inp2["today"] = inp["today"].clone(); inp2["today"][1, 0] = -1e3
        with torch.no_grad():
            c1, c2 = r(**inp), r(**inp2)
        assert torch.equal(c1, c2), f"{k}: masked token leaked into READ"
        with torch.no_grad():                                       # masked == dropped
            one = {kk: (v[:1] if torch.is_tensor(v) else v) for kk, v in inp.items()}
            drop = dict(one, hist=one["hist"][:, 30:], slot_pos=one["slot_pos"][:, 30:], day_type=one["day_type"][:, 30:],
                        hist_mask=one["hist_mask"][:, 30:], day_offset=one["day_offset"][:, 30:])
            assert torch.allclose(r(**one), r(**drop), atol=1e-5), k
        try:
            bad = dict(inp, day_offset=inp["day_offset"].flip(1))
            with torch.no_grad():
                r(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError("reversed history order accepted")


# ---------------------------------------------------------------------------------------------- whole model / plumbing
def test_forward_replay_and_gradients():
    inp = replay_inputs()
    for p in ("S5", "S10"):
        for f in KINDS:
            m = compact(p, f)
            assert m.history_path == f and m.history_reader.today_tokens == "slot"
            with torch.no_grad():
                out = m.forward_replay(**inp)
            assert out["anomaly_logit"].shape == (2, 1) and torch.isfinite(out["anomaly_logit"]).all(), (p, f)
    for f in KINDS:
        m = compact("S5", f).train()
        out = m.forward_replay(**inp)
        torch.nn.functional.binary_cross_entropy_with_logits(out["anomaly_logit"].squeeze(-1),
                                                             torch.tensor([0.0, 1.0])).backward()
        missing = [n for n, p in m.named_parameters() if p.grad is None]
        assert all(n.startswith(("heads.head_reason", "heads.head_confidence")) for n in missing), (f, missing[:5])
        missing_hist = inp["history_mask"].clone(); missing_hist[:] = 0     # 'missing' variant is defined
        with torch.no_grad():
            o = m.eval().forward_replay(**dict(inp, history_mask=missing_hist))
        assert torch.isfinite(o["anomaly_logit"]).all()


def test_setup_compact_init_tf_mamba():
    reinit = trainer_reinit()
    for f in KINDS:
        ftc.seed_all(0)
        m, rep = ftc.setup_model(_args(compact_family=f), "cpu", reinit)
        assert rep["reset"] == ["feature_adapter:reinit+lecun_normal",
                                f"hourslot_encoder:reset_parameters({f} reference init)",
                                f"history_reader:reset_parameters({f} reference init)", "heads:reinit"], rep["reset"]
        assert rep["params"]["total"] == COMPACT_PARAM_COUNTS["S5"][f]
        assert rep["params"]["hour_n_layer"] == COMPACT_PRESETS["S5"][f]["hour_layers"]
        assert "attn_impl_resolved" not in rep and m.sac_modules() == {}
        if f == "mamba":
            for mod in (m.hourslot_encoder, m.history_reader):
                for blk in mod.layers:
                    mx = blk.mixer
                    assert torch.all(mx.D == 1) and float(torch.exp(mx.A_log).min()) >= 1.0
                    assert float(torch.nn.functional.softplus(mx.dt_bias).max()) <= 0.1 + 1e-6
        else:
            s = float(m.history_reader.layers[0].W_Q.weight.std())
            assert 0.017 < s < 0.023, s
        ftc.seed_all(0)
        m2, _ = ftc.setup_model(_args(compact_family=f), "cpu", reinit)
        assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values())), "not seeded"
        assert ftc.safe_sac_diag(m, None, None, None, "cpu", None) is None


def test_validate_and_arch():
    for f in KINDS:
        for bad in (_args(compact_family=f, reader_tokens="T2"), _args(compact_family=f, reader_day_offset=True),
                    _args(compact_family=f, history_path="sisa_sac")):
            try:
                ftc.validate_args(bad)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"accepted {bad}")
        ftc.validate_args(_args(compact_family=f))
        a = ftc.arch_from_args(_args(compact_family=f))
        assert a == {"family": "compact", "preset": "S5", "hour": f, "history_path": f, "cfg": preset_cfg("S5", f)}
        for bad in ({"family": "compact", "hour": f, "reader": {"today_tokens": "minutes"}},
                    {"family": "compact", "hour": f, "attn_impl": "triton_fused"},
                    {"family": "compact", "hour": f, "history_path": "sisa_sac"}):
            try:
                factory.normalize_arch(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted {bad}")


def test_load_for_eval_roundtrip():
    inp = replay_inputs()
    for f in KINDS:
        m = compact("S5", f, seed=3)
        arch = factory.normalize_arch({"family": "compact", "preset": "S5", "hour": f})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.pt")
            torch.save({"model": m.state_dict(), "arch": arch}, path)
            m2, info = factory.load_for_eval(path, "cpu")
            assert info["strict"] and info["arch"]["hour"] == f and "attn_impl_resolved" not in info
            with torch.no_grad():
                assert torch.equal(m2.forward_replay(**inp)["anomaly_logit"], m.forward_replay(**inp)["anomaly_logit"])
            torch.save({"model": m.state_dict()}, path)                # no arch -> refused (reader keys)
            try:
                factory.load_for_eval(path, "cpu")
            except RuntimeError:
                pass
            else:
                raise AssertionError("tf/mamba checkpoint without arch was loaded as v7")


def test_bf16_autocast_cpu_runs():
    inp = replay_inputs()
    for f in KINDS:
        m = compact("S5", f)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            a = m.forward_replay(**inp)["anomaly_logit"].float()
        with torch.no_grad():
            b = m.forward_replay(**inp)["anomaly_logit"]
        assert torch.isfinite(a).all() and float((a - b).abs().max()) < 0.1, (f, float((a - b).abs().max()))


def _main() -> int:
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)
             and f.__module__ == __name__]
    tests.sort(key=lambda nf: nf[1].__code__.co_firstlineno)
    failed = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {name} ({time.time() - t0:.1f}s): {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed in {time.time() - t_all:.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
