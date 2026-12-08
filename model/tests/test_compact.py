"""CPU tests for the compact (~5M / ~10M) RoutineGuard models, HourSISAEncoder and their plumbing.

Needs the official SAC package on the path (PYTHONPATH=<repo>:/ext/sisa-sac/src); every SAC module runs the
exact torch path (attn_impl "torch"/"auto" on CPU). Runs under pytest or directly:

    python tests/test_compact.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ft_common as ftc  # noqa: E402
from src.models import factory  # noqa: E402
from src.models.compact import (COMPACT_BUFFER_COUNTS, COMPACT_PARAM_COUNTS, COMPACT_PRESETS, PARAM_TARGETS,  # noqa: E402
                                CompactRoutineGuard, count_params, preset_cfg, select_v7_blocks)
from src.models.tiers.hour_sisa_encoder import HourSISAEncoder  # noqa: E402
from src.models.tiers.hourslot_encoder import HourSlotEncoder  # noqa: E402

HOUR_TINY = dict(in_dim=128, d_model=128, n_layer=2, n_head=2, d_ff=256, d_state=32, attn_impl="torch")
DH = HOUR_TINY["d_model"]
DAY_OFFSET = np.repeat(np.arange(30, dtype=np.int64), 3)
SLOT_POS = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DAY_TYPE = ((0 - (30 - DAY_OFFSET)) % 7).astype(np.int64)
COMBOS = [(p, f) for p in ("S5", "S10") for f in ("sisa", "v7")]


# ---------------------------------------------------------------------------------------------- helpers
def tiny_hour(seed=0, **kw):
    torch.manual_seed(seed)
    return HourSISAEncoder(**dict(HOUR_TINY, **kw)).eval()


def minutes(B=3, seed=0, d=DH):
    return torch.randn(B, 60, d, generator=torch.Generator().manual_seed(seed))


def compact(preset="S5", family="sisa", seed=0, **reader):
    torch.manual_seed(seed)
    arch = {"family": "compact", "preset": preset, "hour": family}
    if family == "sisa":
        arch["attn_impl"] = "torch"
        if reader:
            arch["reader"] = reader
    return factory.build_model(arch).eval()


def replay_inputs(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(history_features_norm=torch.randn(B, 90, 60, 12, generator=g),
                today_features_norm=torch.randn(B, 3, 60, 12, generator=g),
                day_offset=torch.from_numpy(np.tile(DAY_OFFSET, (B, 1))),
                slot_pos=torch.from_numpy(np.tile(SLOT_POS, (B, 1))),
                day_type=torch.from_numpy(np.tile(DAY_TYPE, (B, 1))),
                history_mask=torch.ones(B, 90), today_mask=torch.ones(B, 3, 60))


def trainer_reinit():
    from personal_finetune_decline import reinit
    return reinit


def _args(**kw):
    base = dict(history_path="v7", reader_preset="A", attn_impl="torch", reader_tokens="T1",
                reader_day_offset=False, sisa_check_mode="sync", freeze_encoders=False, grad_accum=1,
                slot_dropout=0.0, summary_json=None, reset_history=False, batch=4, ckpt=None,
                model="compact", compact_preset="S5", compact_family="sisa", init=None, eval_split="test",
                n_train_persons=4000, n_eval_persons=1000, lr=1e-3)
    base.update(kw)
    return Namespace(**base)


def sac_attn(module):
    return [layer.attn for layer in module.layers]


# ---------------------------------------------------------------------------------------------- import
def test_lazy_import_does_not_import_sisa():
    code = ("import sys; import src.models.compact, src.models.tiers.hour_sisa_encoder, src.models.factory, ft_common; "
            "assert 'sisa' not in sys.modules, 'sisa imported at module load'; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


# ---------------------------------------------------------------------------------------------- presets / counts
def test_preset_param_counts():
    for p, f in COMBOS:
        with torch.device("meta"):
            m = factory.build_model({"family": "compact", "preset": p, "hour": f})
        n = count_params(m)
        assert n == COMPACT_PARAM_COUNTS[p][f], (p, f, n)
        assert sum(b.numel() for b in m.buffers()) == COMPACT_BUFFER_COUNTS[p][f], (p, f)
        assert abs(n / PARAM_TARGETS[p] - 1) <= 0.05, (p, f, n)
        assert m.patch_encoder is None and m.minute_encoder is None and m.vitalguard is None
        names = {k for k, _ in m.named_children()}
        if f == "sisa":
            assert names == {"feature_adapter", "hourslot_encoder", "history_reader", "heads"}, names
            assert m.hourslot_encoder.cfg.d_head == 64 and m.history_reader.cfg.d_head == 64
            assert m.hourslot_encoder.cfg.d_state == 32 and m.history_reader.cfg.d_state == 32
            assert m.history_path == "sisa_sac"
        else:
            assert names == {"feature_adapter", "hourslot_encoder", "history_encoder", "query_refiner", "heads"}, names
            assert m.history_path == "v7"
    for p in ("S5", "S10"):                                  # v7 family within +-5 % of the sisa preset
        rel = COMPACT_PARAM_COUNTS[p]["v7"] / COMPACT_PARAM_COUNTS[p]["sisa"] - 1
        assert abs(rel) <= 0.05, (p, rel)
        assert set(COMPACT_PRESETS[p]["v7"]) == {"d_model", "n_head", "hour_blocks", "history_blocks", "refiner_blocks"}
        assert COMPACT_PRESETS[p]["v7"]["d_model"] == COMPACT_PRESETS[p]["sisa"]["d_model"]
        d = COMPACT_PRESETS[p]["sisa"]["d_model"]
        assert COMPACT_PRESETS[p]["sisa"]["d_ff"] == int(round(8 * d / 3 / 16)) * 16


def test_v7_block_rule_selects_the_presets():
    for p in ("S5", "S10"):
        best, cands, target = select_v7_blocks(p)
        assert target == COMPACT_PARAM_COUNTS[p]["sisa"]
        cfg = COMPACT_PRESETS[p]["v7"]
        assert best["blocks"] == (cfg["hour_blocks"], cfg["history_blocks"], cfg["refiner_blocks"]), (p, best)
        assert best["total"] == COMPACT_PARAM_COUNTS[p]["v7"]


def test_default_444m_builds_unchanged():
    with torch.device("meta"):
        v7 = factory.build_model(None)
        v7b = factory.build_model({"history_path": "v7"})
        sac = factory.build_model({"history_path": "sisa_sac", "reader": "A"})
    n_v7 = count_params(v7)
    assert n_v7 == 444_662_633 and n_v7 + sum(b.numel() for b in v7.buffers()) == 444_724_073
    assert count_params(v7b) == n_v7 and len(v7.state_dict()) == 890
    assert count_params(sac) == 444_681_929
    assert type(v7).__name__ == "SISARoutineGuard" and type(sac).__name__ == "SISARoutineGuard"
    assert factory.normalize_arch(None) == {"history_path": "v7"}
    assert factory.normalize_arch({"history_path": "v7"}) == {"history_path": "v7"}
    assert factory.normalize_arch({"history_path": "sisa_sac"}) == {"history_path": "sisa_sac",
                                                                      "reader": factory.READER_PRESETS["A"]}
    assert isinstance(v7.hourslot_encoder, HourSlotEncoder) and len(v7.hourslot_encoder.blocks) == 10


def test_normalize_compact_arch():
    a = factory.normalize_arch({"family": "compact", "preset": "S10", "hour": "sisa"})
    assert a == {"family": "compact", "preset": "S10", "hour": "sisa", "history_path": "sisa_sac",
                 "cfg": COMPACT_PRESETS["S10"]["sisa"], "attn_impl": "auto",
                 "reader": {"today_tokens": "slot", "use_day_offset": False}}
    assert factory.normalize_arch(a) == a                     # idempotent (what checkpoints store)
    v = factory.normalize_arch({"family": "compact", "preset": "S5", "hour": "v7", "history_path": "v7"})
    assert v == {"family": "compact", "preset": "S5", "hour": "v7", "history_path": "v7",
                 "cfg": COMPACT_PRESETS["S5"]["v7"]}
    for bad in ({"family": "compact", "preset": "S7"}, {"family": "compact", "hour": "rwkv"},
                {"family": "compact", "hour": "v7", "history_path": "sisa_sac"},
                {"family": "compact", "hour": "v7", "reader": {"today_tokens": "minutes"}},
                {"family": "compact", "hour": "sisa", "reader": {"n_layer": 3}},
                {"family": "compact", "hour": "sisa", "cfg": {"bogus": 1}},
                {"family": "huge"}):
        try:
            factory.normalize_arch(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


# ---------------------------------------------------------------------------------------------- HourSISAEncoder
def test_hour_encoder_interface_and_init():
    h = tiny_hour()
    x = minutes()
    with torch.no_grad():
        e, sm = h(x)
    assert e.shape == (3, DH) and sm.shape == (3, 60, DH) and h.out_dim == DH
    assert len(h.state_dict()) == 17 * HOUR_TINY["n_layer"] + 2          # blocks + read_token + final_norm
    for at in sac_attn(h):
        assert torch.all(at.forget_proj.bias == 4.0) and torch.all(at.alpha_proj.bias == -5.0)
        assert torch.all(at.W_C.weight == 0) and torch.all(at.lambda_raw == -1.0)
    with torch.no_grad():
        for p in h.parameters():
            p.add_(0.3)
    h.reset_parameters()
    for at in sac_attn(h):
        assert torch.all(at.forget_proj.bias == 4.0) and torch.all(at.W_C.weight == 0)
    assert torch.all(h.final_norm.weight == 1.0)
    h2 = HourSISAEncoder(**dict(HOUR_TINY, in_dim=48))                    # in_proj when in_dim != d_model
    assert isinstance(h2.in_proj, torch.nn.Linear) and torch.all(h2.in_proj.bias == 0)


def test_hour_encoder_causality():
    h = tiny_hour()
    x = minutes()
    with torch.no_grad():
        ea, sa = h(x)
        for t in (0, 17, 58):
            xb = x.clone(); xb[:, t + 1:] += torch.randn_like(xb[:, t + 1:])
            eb, sb = h(xb)
            assert torch.equal(sa[:, :t + 1], sb[:, :t + 1]), f"minute <= {t} states changed by minutes > {t}"
            assert not torch.allclose(ea, eb)
        for j in (0, 30, 59):                                    # READ depends on every valid minute
            xb = x.clone(); xb[:, j] += torch.randn(3, DH)
            eb, sb = h(xb)
            assert not torch.allclose(ea, eb), f"minute {j} does not reach HOUR_READ"
            if j > 0:
                assert torch.equal(sa[:, :j], sb[:, :j])


def test_hour_encoder_order_matters_without_pe():
    h = tiny_hour()
    x = minutes()
    with torch.no_grad():
        ea, _ = h(x)
        eb, _ = h(x.flip(1))
    assert not torch.allclose(ea, eb, atol=1e-5), "reversing the minutes did not change slot_embed"


def test_hour_encoder_mask_ones_equals_none():
    h = tiny_hour()
    x = minutes()
    with torch.no_grad():
        e0, s0 = h(x)
        e1, s1 = h(x, torch.ones(3, 60))
    assert torch.equal(e0, e1) and torch.equal(s0, s1)


def test_hour_encoder_padded_minutes_ignored():
    h = tiny_hour()
    x = minutes()
    m = torch.ones(3, 60)
    m[0, 30:] = 0; m[1, ::2] = 0; m[2, :5] = 0
    x2 = x.clone(); x2[m == 0] = 1e3 * torch.randn(int((m == 0).sum()), DH)
    with torch.no_grad():
        e1, s1 = h(x, m)
        e2, s2 = h(x2, m)
    assert torch.equal(e1, e2), "padded minute content leaked into slot_embed"
    assert torch.equal(s1, s2)
    assert torch.all(s1[m == 0] == 0), "slot_minutes not re-masked"
    # masking == dropping: minute 10 invalid  vs  the same valid minutes in order with the pad at the end
    keep = [i for i in range(60) if i != 10]
    ma = torch.ones(1, 60); ma[0, 10] = 0
    xb = torch.cat([x[:1, keep], torch.zeros(1, 1, DH)], 1)
    mb = torch.ones(1, 60); mb[0, 59] = 0
    with torch.no_grad():
        ea, sa = h(x[:1], ma)
        eb, sb = h(xb, mb)
    assert torch.allclose(ea, eb, atol=1e-6), float((ea - eb).abs().max())
    assert torch.allclose(sa[:, keep], sb[:, :59], atol=1e-6)


def test_hour_encoder_all_invalid_zeros():
    h = tiny_hour()
    x = minutes()
    m = torch.ones(3, 60); m[0] = 0
    with torch.no_grad():
        e, s = h(x, m)
        e_alone, s_alone = h(x[1:], m[1:])
    assert torch.isfinite(e).all() and torch.isfinite(s).all()
    assert torch.all(e[0] == 0) and torch.all(s[0] == 0)
    assert torch.allclose(e[1:], e_alone, atol=1e-6) and torch.allclose(s[1:], s_alone, atol=1e-6)
    hb = tiny_hour().train()                                   # gradients stay finite through the all-invalid row
    xg = x.clone().requires_grad_(True)
    e, s = hb(xg, m)
    (e.sum() + s.sum()).backward()
    assert torch.isfinite(xg.grad).all() and torch.all(xg.grad[0] == 0)


def test_hour_encoder_scatter_back_order():
    """slot_minutes[b, j] (valid j) must equal the state of minute j in a reference run over the compacted
    sequence [valid minutes | READ] without padding; slot_embed equals the READ state."""
    h = tiny_hour()
    x = minutes()
    m = torch.ones(3, 60)
    m[0, [3, 7, 8, 40]] = 0; m[1, 50:] = 0; m[2, 0] = 0
    with torch.no_grad():
        e, s = h(x, m)
        for b in range(3):
            idx = torch.nonzero(m[b] > 0).squeeze(-1)
            seq = torch.cat([h.in_proj(x[b:b + 1, idx]), h.read_token.view(1, 1, -1)], 1)
            for layer in h.layers:
                seq = layer(seq)
            seq = h.final_norm(seq)
            assert torch.allclose(s[b, idx], seq[0, :-1], atol=1e-5), (b, float((s[b, idx] - seq[0, :-1]).abs().max()))
            assert torch.allclose(e[b], seq[0, -1], atol=1e-5)
        _, _, xh, order, ridx = h(x, m, return_hidden=True)
    assert torch.equal(ridx, (m > 0).sum(1))
    assert torch.equal(order[1, :50], torch.arange(50)) and int(order[1, 50]) == 60          # minutes, READ,
    assert torch.equal(order[1, 51:], torch.arange(50, 60))                                  # then padding


def test_hour_encoder_gradients_reach_every_parameter():
    h = tiny_hour().train()
    m = torch.ones(3, 60); m[0, 20:] = 0
    e, s = h(minutes(), m)
    (e.pow(2).mean() + s.mean() + e.sum() * 1e-3).backward()
    for n, p in h.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert all(float(at.W_C.weight.grad.abs().sum()) > 0 for at in sac_attn(h))


# ---------------------------------------------------------------------------------------------- full compact model
def test_forward_replay_shapes_all_combos():
    inp = replay_inputs()
    for p, f in COMBOS:
        m = compact(p, f)
        d = COMPACT_PRESETS[p][f]["d_model"]
        with torch.no_grad():
            o = m.forward_replay(**inp)
        assert o["anomaly_logit"].shape == (2, 1) and o["anomaly_score"].shape == (2, 1), (p, f)
        assert o["center_cls"].shape == (2, d) and o["today_slot_embeds"].shape == (2, 3, d)
        assert o["slot_minutes"].shape == (2, 3, 60, d) and o["vitalguard"] is None
        assert all(torch.isfinite(o[k]).all() for k in ("anomaly_logit", "center_cls")), (p, f)
        z = dict(inp, history_features_norm=torch.zeros_like(inp["history_features_norm"]))
        with torch.no_grad():
            assert not torch.equal(m.forward_replay(**z)["anomaly_logit"], o["anomaly_logit"]), (p, f)
        try:
            m.encode_daily_patch_tokens(None, None)
        except NotImplementedError:
            pass
        else:
            raise AssertionError("compact model has a phone route")


def test_t2_uses_hour_encoder_minute_tokens():
    m = compact("S10", "sisa", today_tokens="minutes")
    assert m.history_reader.today_tokens == "minutes"
    seen = {}
    h = m.history_reader.register_forward_pre_hook(lambda mod, a: seen.__setitem__("today", (a[4], a[5])))
    inp = replay_inputs()
    inp["today_mask"] = inp["today_mask"].clone(); inp["today_mask"][:, 2, 40:] = 0
    try:
        with torch.no_grad():
            o = m.forward_replay(**inp)
    finally:
        h.remove()
    today, valid = seen["today"]
    assert today.shape == (2, 180, 256) and valid.shape == (2, 180) and int(valid.sum()) == 2 * 160
    assert torch.equal(today.reshape(2, 3, 60, -1), o["slot_minutes"])
    assert torch.all(o["slot_minutes"][:, 2, 40:] == 0)
    inp2 = dict(inp, today_features_norm=inp["today_features_norm"].clone())
    inp2["today_features_norm"][:, 2, 40:] += 50.0                     # change only masked today minutes
    with torch.no_grad():
        assert torch.equal(m.forward_replay(**inp2)["anomaly_logit"], o["anomaly_logit"])
    m.train()
    m.forward_replay(**inp)["anomaly_logit"].sum().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert all(n.startswith(("heads.head_reason", "heads.head_confidence")) for n in missing), missing[:5]


def test_gradients_reach_every_compact_parameter():
    for f in ("sisa", "v7"):
        m = compact("S5", f).train()
        out = m.forward_replay(**replay_inputs())
        torch.nn.functional.binary_cross_entropy_with_logits(out["anomaly_logit"].squeeze(-1),
                                                             torch.tensor([0.0, 1.0])).backward()
        missing = [n for n, p in m.named_parameters() if p.grad is None]
        # reason/confidence heads are untrained by the recipe (BCE on anomaly_logit only)
        assert all(n.startswith(("heads.head_reason", "heads.head_confidence")) for n in missing), (f, missing[:5])


def test_param_report_compact():
    m = compact("S5", "sisa")
    pr = ftc.param_report(m)
    assert pr["total"] == COMPACT_PARAM_COUNTS["S5"]["sisa"] == pr["replay_path"] == pr["trainable"]
    assert set(pr["by_module"]) == {"feature_adapter", "hourslot_encoder", "history_reader", "heads"}
    assert pr["hour_n_layer"] == 4 and pr["reader_n_layer"] == 6 and pr["hour_per_layer"] == pr["reader_per_layer"]
    pv = ftc.param_report(compact("S5", "v7"))
    assert pv["total"] == COMPACT_PARAM_COUNTS["S5"]["v7"] and "hour_n_layer" not in pv


# ---------------------------------------------------------------------------------------------- reinit guard / setup
def test_safe_reinit_refuses_hour_sisa_encoder():
    reinit = trainer_reinit()
    for mod in (tiny_hour(), compact("S5", "sisa"), compact("S5", "sisa").hourslot_encoder):
        try:
            ftc.safe_reinit(mod, reinit)
        except RuntimeError as e:
            assert "reset_parameters" in str(e)
        else:
            raise AssertionError(f"safe_reinit accepted {type(mod).__name__}")
    assert ftc._is_sac_module(tiny_hour())
    ftc.safe_reinit(compact("S5", "v7").hourslot_encoder, reinit)    # the v7-family hour encoder is plain torch


def test_setup_compact_init():
    reinit = trainer_reinit()
    for fam in ("sisa", "v7"):
        ftc.seed_all(0)
        m, rep = ftc.setup_model(_args(compact_family=fam), "cpu", reinit)
        assert rep["arch"]["family"] == "compact" and rep["init"] == "scratch" and rep["load"]["ckpt"] is None
        assert rep["params"]["total"] == COMPACT_PARAM_COUNTS["S5"][fam]
        sd = m.state_dict()
        assert torch.all(sd["heads.head_anomaly.0.bias"] == 0) and torch.all(sd["feature_adapter.net.0.bias"] == 0)
        d = COMPACT_PRESETS["S5"][fam]["d_model"]
        for k, fan_in in (("feature_adapter.net.0.weight", 12), ("feature_adapter.net.2.weight", d),
                          ("feature_adapter.net.4.weight", d)):        # scale-preserving N(0, 1/fan_in)
            s = float(sd[k].std())
            assert abs(s * fan_in ** 0.5 - 1) < 0.1, (k, s)
        s = float(sd["heads.head_anomaly.0.weight"].std())
        assert 0.017 < s < 0.023, s                                  # the rest: reinit N(0, .02)
        if fam == "sisa":
            assert rep["reset"] == ["feature_adapter:reinit+lecun_normal", "hourslot_encoder:reset_parameters(SAC init)",
                                    "history_reader:reset_parameters(SAC init)", "heads:reinit"]
            assert rep["attn_impl_resolved"] == "torch"
            assert rep["attn_impl_resolved_by_module"] == {"hourslot_encoder": "torch", "history_reader": "torch"}
            for mod in (m.hourslot_encoder, m.history_reader):           # SAC init survives setup
                for at in sac_attn(mod):
                    assert torch.all(at.forget_proj.bias == 4.0) and torch.all(at.alpha_proj.bias == -5.0)
                    assert torch.all(at.W_C.weight == 0) and torch.all(at.lambda_raw == -1.0)
                    assert at.lambda_raw.dtype == torch.float32
        else:
            assert rep["reset"] == ["feature_adapter:reinit+lecun_normal", "hourslot_encoder:reinit+in_proj:lecun_normal",
                                    "history_encoder:reinit", "query_refiner:reinit", "heads:reinit"]
            s = float(sd["hourslot_encoder.in_proj.weight"].std())
            assert abs(s * d ** 0.5 - 1) < 0.1, s
            assert torch.all(sd["hourslot_encoder.in_proj.bias"] == 0)
            s = float(sd["hourslot_encoder.blocks.0.block.ffn.w1.weight"].std())
            assert 0.017 < s < 0.023, s
            assert "attn_impl_resolved" not in rep
            assert torch.all(sd["hourslot_encoder.norm.weight"] == 1) and torch.all(sd["history_encoder.norm.bias"] == 0)
            assert torch.all(sd["query_refiner.blocks.0.ffn.w1.bias"] == 0)
    ftc.seed_all(0)
    a, _ = ftc.setup_model(_args(), "cpu", reinit)
    ftc.seed_all(0)
    b, _ = ftc.setup_model(_args(), "cpu", reinit)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())), "not seeded"
    t2, rep2 = ftc.setup_model(_args(reader_tokens="T2"), "cpu", reinit)
    assert rep2["arch"]["reader"]["today_tokens"] == "minutes" and t2.history_reader.today_tokens == "minutes"


def test_validate_args_compact():
    for bad in (_args(init="v7"), _args(freeze_encoders=True), _args(compact_family="v7", reader_tokens="T2"),
                _args(compact_family="v7", history_path="sisa_sac"), _args(model="v7_444m", init="scratch")):
        try:
            ftc.validate_args(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    ftc.validate_args(_args(init="scratch"))
    ftc.validate_args(_args(history_path="sisa_sac"))
    ftc.validate_args(_args(model="v7_444m", init="v7"))
    ftc.validate_args(Namespace(**{k: v for k, v in vars(_args(model="v7_444m")).items()
                                   if k not in ("model", "init", "eval_split", "compact_preset", "compact_family")}))


def test_stdout_rules():
    import contextlib
    import io

    reinit = trainer_reinit()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, rep = ftc.setup_model(_args(compact_family="v7"), "cpu", reinit)
    assert buf.getvalue().startswith("[setup] model=compact preset=S5 family=v7"), buf.getvalue()
    assert not ftc.july_literal(rep["arch"]) and ftc.july_literal({"history_path": "v7"})
    assert not ftc.july_literal({"history_path": "sisa_sac", "reader": {}})
    assert ftc.reset_message(rep, "JULY").startswith("[init] scratch: feature_adapter:reinit")
    assert ftc.bce_suffix(rep, {"bce_real": 0.5}) == " bce_real=0.5000"
    assert ftc.bce_suffix({"arch": {"history_path": "v7"}}, {"bce_real": 0.5}) == ""
    assert ftc.bce_suffix({"arch": {"history_path": "sisa_sac"}}, {"bce_real": 0.25}) == " bce_real=0.2500"


# ---------------------------------------------------------------------------------------------- eval split / bce
def test_eval_split():
    t = _args()
    assert np.array_equal(ftc.eval_pids(t), np.arange(4000, 5000)) and ftc.eval_pids(t).dtype == np.arange(3).dtype
    assert ftc.split_note(t) == ""
    a = ftc.eval_rng(t).random(5); b = np.random.default_rng(9999).random(5)
    assert np.array_equal(a, b)
    v = _args(eval_split="val")
    assert np.array_equal(ftc.eval_pids(v), np.arange(5000, 6000))
    assert np.array_equal(ftc.eval_rng(v).random(5), np.random.default_rng(7777).random(5))
    assert "5000..5999" in ftc.split_note(v)
    legacy = Namespace(n_train_persons=4000, n_eval_persons=1000)          # no eval_split attribute -> test
    assert np.array_equal(ftc.eval_pids(legacy), np.arange(4000, 5000))
    import eval_history_suite as ehs
    R = np.random.default_rng(0).random((500, 12)).astype(np.float32)
    _, es_t = ehs.build_evalset("decline", 2, R=R)
    _, es_v = ehs.build_evalset("decline", 2, R=R, eval_split="val")
    import personal_finetune_decline as pfd
    erng = np.random.default_rng(9999)
    ref = [pfd.make_batch(R, np.arange(4000, 5000), erng, 4) for _ in range(2)]
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2]) for x, y in zip(es_t, ref))
    erng = np.random.default_rng(7777)
    ref_v = [pfd.make_batch(R, np.arange(5000, 6000), erng, 4) for _ in range(2)]
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(es_v, ref_v))


def test_bce_logits_matches_torch():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(257, generator=g) * 8
    y = (torch.rand(257, generator=g) > 0.5).float()
    ref = float(torch.nn.functional.binary_cross_entropy_with_logits(z.double(), y.double()))
    assert abs(ftc.bce_logits(y.numpy(), z.numpy()) - ref) < 1e-12
    assert np.isfinite(ftc.bce_logits([1.0, 0.0], [1e4, -1e4]))


# ---------------------------------------------------------------------------------------------- factory round trip
def test_load_for_eval_roundtrip_compact():
    inp = replay_inputs()
    for p, f in (("S5", "sisa"), ("S5", "v7")):
        m = compact(p, f, seed=3)
        with torch.no_grad():                                          # trained-like: W_C != 0
            for mod in m.sac_modules().values():
                for at in sac_attn(mod):
                    at.W_C.weight.normal_(std=0.02)
        arch = factory.normalize_arch({"family": "compact", "preset": p, "hour": f,
                                       **({"attn_impl": "triton_fused"} if f == "sisa" else {})})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.pt")
            torch.save({"model": m.state_dict(), "arch": arch}, path)
            m2, info = factory.load_for_eval(path, "cpu")
            assert info["strict"] and not info["legacy"] and info["arch"]["family"] == "compact"
            with torch.no_grad():
                assert torch.equal(m2.forward_replay(**inp)["anomaly_logit"], m.forward_replay(**inp)["anomaly_logit"])
            if f == "sisa":
                assert info["arch"]["attn_impl"] == "auto" and info["attn_impl_resolved"] == "torch"
                assert info["attn_impl_resolved_by_module"] == {"hourslot_encoder": "torch", "history_reader": "torch"}
                assert m2.hourslot_encoder.cfg.attn_impl == "auto" and m2.history_reader.cfg.attn_impl == "auto"
                torch.save({"model": m.state_dict()}, path)                # no arch -> refused
                try:
                    factory.load_for_eval(path, "cpu")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("compact checkpoint without arch was loaded as v7")
            else:
                assert "attn_impl_resolved" not in info
                assert factory.resolve_attn_impl(m2, "cpu") == "n/a (v7 path)"


def test_resolve_attn_impl_mixed_and_cpu_refusal():
    m = compact("S5", "sisa")
    m.hourslot_encoder.set_attn_impl("torch"); m.history_reader.set_attn_impl("auto")
    assert factory.resolve_attn_impl(m, "cpu") == "torch"
    m.set_attn_impl("triton_fused")
    try:
        factory.resolve_attn_impl(m, "cpu")
    except ValueError as e:
        assert "CUDA" in str(e)
    else:
        raise AssertionError("triton_fused resolved on CPU")
    try:
        with torch.no_grad():
            m.forward_replay(**replay_inputs())
    except ValueError:
        pass
    else:
        raise AssertionError("triton_fused ran on CPU")


# ---------------------------------------------------------------------------------------------- runner
def _main() -> int:
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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
