"""CPU tests for the paper-2 SAC SISA history path (HistorySISAReader) and its plumbing.

Tiny configs only (d_model 128, 2 heads -> d_head 64, d_state 32, 2 layers, attn_impl="torch"); the
full-size counts are checked on the meta device (no memory). Needs the official SAC package on the
path (PYTHONPATH=<repo>:/ext/sisa-sac/src). Runs under pytest or directly:

    python tests/test_history_reader.py
"""
from __future__ import annotations

import copy
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import types
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ft_common as ftc  # noqa: E402
from src.models import factory  # noqa: E402
from src.models.feature_adapter import FeatureMinuteAdapter  # noqa: E402
from src.models.full_model import SISARoutineGuard  # noqa: E402
from src.models.heads import OutputHeads  # noqa: E402
from src.models.tiers import HistoryEncoder, HourSlotEncoder, MinuteEncoder, PatchEncoder, QueryRefiner  # noqa: E402
from src.models.tiers.history_reader import HistorySISAReader, _import_sisa, sisa_provenance, today_day_type  # noqa: E402
from src.models.vitalguard import VitalGuard  # noqa: E402

TINY = dict(d_model=128, n_layer=2, n_head=2, d_ff=256, d_state=32, attn_impl="torch")
D = TINY["d_model"]
DAY_OFFSET = np.repeat(np.arange(30, dtype=np.int64), 3)
SLOT_POS = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DAY_TYPE = ((0 - (30 - DAY_OFFSET)) % 7).astype(np.int64)      # as in the trainers (anchor weekday 0)


# ---------------------------------------------------------------------------------------------- helpers
def tiny_reader(seed=0, **kw):
    torch.manual_seed(seed)
    return HistorySISAReader(in_dim=D, **dict(TINY, **kw)).eval()


def reader_inputs(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(hist=torch.randn(B, 90, D, generator=g),
                slot_pos=torch.from_numpy(np.tile(SLOT_POS, (B, 1))),
                day_type=torch.from_numpy(np.tile(DAY_TYPE, (B, 1))),
                hist_mask=torch.ones(B, 90),
                today=torch.randn(B, 3, D, generator=g),
                today_valid=torch.ones(B, 3, dtype=torch.bool),
                day_offset=torch.from_numpy(np.tile(DAY_OFFSET, (B, 1))))


def tiny_parts():
    return dict(patch_encoder=PatchEncoder(),
                minute_encoder=MinuteEncoder(in_dim=256, hidden_dim=64, n_blocks=1, n_heads=2),
                feature_adapter=FeatureMinuteAdapter(in_dim=12, hidden_dim=32, out_dim=48),
                hourslot_encoder=HourSlotEncoder(in_dim=48, hidden_dim=D, n_blocks=1, n_heads=2),
                vitalguard=VitalGuard(hidden_dim=32, n_blocks=1, n_heads=2))


def tiny_model(history_path="sisa_sac", seed=0, reader=None):
    torch.manual_seed(seed)
    kw = tiny_parts()
    if history_path == "v7":
        return SISARoutineGuard(history_encoder=HistoryEncoder(hidden_dim=D, n_blocks=1, n_heads=2),
                                query_refiner=QueryRefiner(hidden_dim=D, n_blocks=1, n_heads=2),
                                heads=OutputHeads(in_dim=D), **kw)
    return SISARoutineGuard(history_path="sisa_sac", reader_cfg=dict(TINY, **(reader or {})), **kw)


def tiny_builder(arch):
    """factory.build_model stand-in: same arch semantics, tiny modules (reader dims from TINY)."""
    arch = factory.normalize_arch(arch)
    if arch["history_path"] == "v7":
        return tiny_model("v7")
    r = arch["reader"]
    extra = {k: r[k] for k in ("attn_impl", "today_tokens", "use_day_offset") if k in r}
    return tiny_model("sisa_sac", reader=extra)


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


def sac_attn_modules(reader):
    return [layer.attn for layer in reader.layers]


# ---------------------------------------------------------------------------------------------- import / provenance
def test_lazy_import_does_not_import_sisa():
    code = ("import sys; import src.models, src.models.tiers, src.models.full_model, src.models.factory, ft_common; "
            "assert 'sisa' not in sys.modules, 'sisa imported at module load'; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def test_import_guard_catches_shadowing():
    real = sys.modules.get("sisa")
    fake = types.ModuleType("sisa")
    fake.__file__ = "/workspace/backbone_compare/sisa.py"
    fake.SISALayer = object                                  # what backbone_compare/sisa.py has
    sys.modules["sisa"] = fake
    try:
        try:
            _import_sisa()
        except ImportError as e:
            assert "backbone_compare/sisa.py" in str(e)
        else:
            raise AssertionError("shadowed sisa was accepted")
    finally:
        if real is not None:
            sys.modules["sisa"] = real
        else:
            sys.modules.pop("sisa", None)


def test_sisa_provenance_hash():
    sisa = _import_sisa()
    prov = sisa_provenance(sisa)
    assert prov["version"] == "0.1.0", prov
    root = os.path.dirname(sisa.__file__)
    h = hashlib.sha256()
    for fn in ("modeling.py", "functional.py", "config.py"):
        with open(os.path.join(root, fn), "rb") as f:
            h.update(f.read())
    assert prov["sha256"] == h.hexdigest()
    r = tiny_reader()
    assert r.sisa_provenance["sha256"] == prov["sha256"]
    assert all(type(layer) is sisa.SISABlock and type(layer.attn) is sisa.SISAAttention for layer in r.layers)


# ---------------------------------------------------------------------------------------------- counts
def test_tiny_param_and_key_count():
    r = tiny_reader()
    cfg = r.cfg
    per_layer = (cfg.num_parameters() - cfg.vocab_size * cfg.d_model - cfg.d_model) // cfg.n_layer
    assert sum(p.numel() for p in r.layers[0].parameters()) == per_layer
    extras = D + 3 * D + 7 * D + 3 * D + D                     # final norm, slot_pos, day_type, role, READ
    assert sum(p.numel() for p in r.parameters()) == cfg.n_layer * per_layer + extras
    assert len(r.state_dict()) == 17 * cfg.n_layer + 5


def test_full_size_counts_on_meta():
    with torch.device("meta"):
        v7 = factory.build_model({"history_path": "v7"})
        sac = factory.build_model({"history_path": "sisa_sac", "reader": "A"})
    assert v7.history_path == "v7" and not hasattr(v7, "history_reader")
    assert hasattr(v7, "history_encoder") and hasattr(v7, "query_refiner")
    assert sum(p.numel() for p in v7.parameters()) == 444_662_633
    assert len(v7.state_dict()) == 890
    assert not hasattr(sac, "history_encoder") and not hasattr(sac, "query_refiner")
    rd = sac.history_reader
    assert sum(p.numel() for p in rd.parameters()) == 239_521_632
    assert sum(p.numel() for p in rd.layers[0].parameters()) == 13_305_904
    assert len(rd.layers) == 18 and rd.cfg.d_head == 64 and rd.cfg.d_state == 32
    assert sum(p.numel() for p in sac.parameters()) == 444_681_929
    assert sum(1 for k in sac.state_dict() if k.startswith("history_reader.")) == 311
    pr = ftc.param_report(sac)
    assert pr["replay_path"] == 384_366_694, pr
    assert ftc.param_report(v7)["replay_path"] == 384_347_398


# ---------------------------------------------------------------------------------------------- init (V5)
def test_sac_init_after_reset():
    r = tiny_reader()
    with torch.no_grad():
        for p in r.parameters():
            p.add_(0.5)                                   # wreck everything, then reset
    r.reset_parameters()
    for at in sac_attn_modules(r):
        assert torch.all(at.forget_proj.bias == 4.0)
        assert torch.all(at.alpha_proj.bias == -5.0)
        assert torch.all(at.W_C.weight == 0)
        assert torch.all(at.lambda_raw == -1.0) and at.lambda_raw.dtype == torch.float32
        s = float(at.theta_proj.weight.detach().std())
        assert 0.009 <= s <= 0.011, s
    for m in r.modules():
        if type(m).__name__ == "RMSNorm":
            assert torch.all(m.weight == 1.0)
    rb = copy.deepcopy(r).to(torch.bfloat16)
    assert all(at.lambda_raw.dtype == torch.float32 for at in sac_attn_modules(rb))


def test_safe_reinit_guard_and_why():
    reinit = trainer_reinit()
    r = tiny_reader()
    try:
        ftc.safe_reinit(r, reinit)
    except RuntimeError as e:
        assert "reset_parameters" in str(e)
    else:
        raise AssertionError("safe_reinit accepted a SAC module")
    try:                                                   # also when the SAC module is nested
        ftc.safe_reinit(tiny_model("sisa_sac"), reinit)
    except RuntimeError:
        pass
    else:
        raise AssertionError("safe_reinit accepted a model containing a SAC module")
    heads = OutputHeads(in_dim=D)
    ftc.safe_reinit(heads, reinit)                         # plain Linear -> allowed
    assert torch.all(heads.head_anomaly[0].bias == 0)
    r2 = tiny_reader()                                     # what the guard prevents:
    reinit(r2)
    at = r2.layers[0].attn
    assert torch.all(at.forget_proj.bias == 0) and torch.all(at.lambda_raw == 0) and float(at.W_C.weight.detach().abs().sum()) > 0


# ---------------------------------------------------------------------------------------------- backend switch
def test_set_attn_impl_shared_cfg():
    r = tiny_reader()
    assert all(layer.config is r.cfg and layer.attn.config is r.cfg for layer in r.layers)
    r.set_attn_impl("triton_fused")                        # valid shape (d_head 64, d_state 32)
    assert all(layer.attn.config.attn_impl == "triton_fused" for layer in r.layers)
    try:
        with torch.no_grad():
            r(**reader_inputs())
    except ValueError as e:                                # fails loudly on CPU instead of falling back
        assert "CUDA" in str(e)
    else:
        raise AssertionError("triton_fused ran on CPU")
    r.set_attn_impl("torch")
    try:
        r.set_attn_impl("bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bogus impl accepted")
    assert r.attn_impl == "torch"
    try:
        HistorySISAReader(in_dim=256, d_model=256, n_layer=1, n_head=2, d_ff=64, attn_impl="triton_fused")
    except ValueError as e:                                # d_head 128 -> Triton shape refused at build time
        assert "d_head" in str(e)
    else:
        raise AssertionError("triton_fused with d_head 128 was accepted")


# ---------------------------------------------------------------------------------------------- token layout
def test_today_weekday_and_layout():
    dt = torch.from_numpy(np.tile(DAY_TYPE, (2, 1)))
    assert DAY_TYPE[-1] == 6 and torch.all(today_day_type(dt) == 0)
    r = tiny_reader()
    seen = []
    h = r.day_type_embed.register_forward_hook(lambda m, a, o: seen.append(a[0].clone()))
    with torch.no_grad():
        c, x, order, read_idx = r(**reader_inputs(), return_hidden=True)
    h.remove()
    assert torch.equal(seen[0], dt) and torch.equal(seen[1], torch.zeros(2, 3, dtype=torch.long))
    assert x.shape == (2, 94, D) and torch.all(read_idx == 93)
    assert torch.equal(order, torch.arange(94).expand(2, -1))          # all valid -> identity packing
    assert torch.equal(c, x[:, 93])


def test_day_offset_must_be_non_decreasing():
    r = tiny_reader()
    inp = reader_inputs()
    inp["day_offset"] = inp["day_offset"].flip(1)
    try:
        with torch.no_grad():
            r(**inp)
    except ValueError as e:
        assert "oldest" in str(e)
    else:
        raise AssertionError("reversed day_offset accepted")


# ---------------------------------------------------------------------------------------------- causality (V7)
def test_causality_today_does_not_touch_history_states():
    r = tiny_reader()
    a = reader_inputs()
    b = dict(a, today=a["today"] + torch.randn_like(a["today"]))
    with torch.no_grad():
        ca, xa, _, _ = r(**a, return_hidden=True)
        cb, xb, _, _ = r(**b, return_hidden=True)
    assert torch.equal(xa[:, :90], xb[:, :90]), "history states changed when only today changed"
    assert not torch.allclose(ca, cb)


def test_causality_history_slot():
    r = tiny_reader()
    a = reader_inputs()
    with torch.no_grad():
        ca, xa, _, _ = r(**a, return_hidden=True)
        for j in (0, 44, 89):
            hist = a["hist"].clone()
            hist[:, j] += torch.randn(hist.shape[0], D)
            cb, xb, _, _ = r(**dict(a, hist=hist), return_hidden=True)
            assert not torch.allclose(ca, cb), f"slot {j} does not reach center_cls"
            if j > 0:
                assert torch.equal(xa[:, :j], xb[:, :j]), f"positions < {j} changed"


def test_history_order_is_used_without_pe():
    r = tiny_reader()
    a = reader_inputs()
    B = a["hist"].shape[0]
    rev = lambda t: t.reshape(B, 30, 3, *t.shape[2:]).flip(1).reshape(t.shape)   # reverse days, keep h-1,h,h+1
    b = dict(a, hist=rev(a["hist"]), day_type=rev(a["day_type"]), slot_pos=rev(a["slot_pos"]), day_offset=None)
    a2 = dict(a, day_offset=None)
    with torch.no_grad():
        ca, cb = r(**a2), r(**b)
    assert not torch.allclose(ca, cb, atol=1e-5), "reversing the history days did not change center_cls"


# ---------------------------------------------------------------------------------------------- masking (V8)
def test_masked_slot_content_is_ignored():
    r = tiny_reader()
    a = reader_inputs()
    for j in (0, 45, 89):
        m = a["hist_mask"].clone(); m[:, j] = 0
        h1 = a["hist"].clone(); h2 = a["hist"].clone(); h2[:, j] = 1e3 * torch.randn(2, D)
        with torch.no_grad():
            c1 = r(**dict(a, hist=h1, hist_mask=m))
            c2 = r(**dict(a, hist=h2, hist_mask=m))
        assert torch.equal(c1, c2), f"masked slot {j} leaked"


def test_masking_equals_dropping_the_slot():
    r = tiny_reader()
    a = reader_inputs()
    j = 30
    m = a["hist_mask"].clone(); m[:, j] = 0
    keep = [i for i in range(90) if i != j]
    with torch.no_grad():
        c_mask = r(**dict(a, hist_mask=m))
        c_drop = r(hist=a["hist"][:, keep], slot_pos=a["slot_pos"][:, keep], day_type=a["day_type"][:, keep],
                   hist_mask=None, today=a["today"], today_valid=a["today_valid"], day_offset=a["day_offset"][:, keep])
    assert torch.allclose(c_mask, c_drop, atol=1e-5, rtol=1e-5), float((c_mask - c_drop).abs().max())


def test_all_missing_history_and_today():
    r = tiny_reader()
    a = reader_inputs()
    with torch.no_grad():
        c, _, order, ridx = r(**dict(a, hist_mask=torch.zeros(2, 90)), return_hidden=True)
        assert torch.all(ridx == 3) and torch.isfinite(c).all()
        assert torch.equal(order[:, :4], torch.tensor([[90, 91, 92, 93]] * 2))
        c0, _, order0, ridx0 = r(**dict(a, hist_mask=torch.zeros(2, 90), today_valid=torch.zeros(2, 3, dtype=torch.bool)),
                                 return_hidden=True)
        assert torch.all(ridx0 == 0) and torch.isfinite(c0).all() and torch.all(order0[:, 0] == 93)
        # h = 0 boundary: every slot_pos 0 invalid -> 60 valid history slots, READ at 63
        m = a["hist_mask"].clone(); m[:, 0::3] = 0
        _, _, _, ridx_b = r(**dict(a, hist_mask=m), return_hidden=True)
        assert torch.all(ridx_b == 63)


# ---------------------------------------------------------------------------------------------- gradients (V9)
def test_gradients_reach_every_reader_parameter():
    r = tiny_reader().train()
    a = reader_inputs()
    c = r(**a)
    (c.pow(2).mean() + c.sum() * 1e-3).backward()
    for n, p in r.named_parameters():
        assert p.grad is not None, n
        assert torch.isfinite(p.grad).all(), n
    for i, at in enumerate(sac_attn_modules(r)):
        assert float(at.W_C.weight.grad.abs().sum()) > 0, f"W_C.grad == 0 in layer {i}"


# ---------------------------------------------------------------------------------------------- full model (tiny)
def test_full_model_sisa_sac_output_contract():
    sac, v7 = tiny_model("sisa_sac").eval(), tiny_model("v7").eval()
    inp = replay_inputs()
    with torch.no_grad():
        o_s, o_v = sac.forward_replay(**inp), v7.forward_replay(**inp)
    assert set(o_s) == set(o_v)
    for k in ("anomaly_score", "anomaly_logit", "reason_tags", "confidence"):
        assert o_s[k].shape == o_v[k].shape, k
    assert o_s["center_cls"].shape == (2, D) and o_s["today_slot_embeds"].shape == (2, 3, D)
    assert not torch.allclose(o_s["center_cls"], o_s["today_slot_embeds"][:, 1])
    assert not hasattr(sac, "history_encoder") and not hasattr(sac, "query_refiner")
    t2 = tiny_model("sisa_sac", reader={"today_tokens": "minutes"}).eval()
    with torch.no_grad():
        o_t2 = t2.forward_replay(**inp)
    assert o_t2["anomaly_logit"].shape == (2, 1) and torch.isfinite(o_t2["anomaly_logit"]).all()
    do = tiny_model("sisa_sac", reader={"use_day_offset": True}).eval()
    with torch.no_grad():
        assert torch.isfinite(do.forward_replay(**inp)["anomaly_logit"]).all()


def test_full_model_rejects_bad_combinations():
    for kw in (dict(history_path="nope"), dict(history_path="v7", reader_cfg={"d_model": 8})):
        try:
            SISARoutineGuard(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {kw}")


def _save(obj, d, name):
    p = os.path.join(d, name)
    torch.save(obj, p)
    return p


def test_load_v7_init_key_sets():
    v7 = tiny_model("v7", seed=1)
    with tempfile.TemporaryDirectory() as d:
        p = _save({"model": v7.state_dict(), "epoch": 19}, d, "v7tiny.pt")
        sac = tiny_model("sisa_sac", seed=2)
        rep = factory.load_v7_init(sac, p)
        n_reader = sum(1 for k in sac.state_dict() if k.startswith("history_reader."))
        n_he = sum(1 for k in v7.state_dict() if k.startswith("history_encoder."))
        n_qr = sum(1 for k in v7.state_dict() if k.startswith("query_refiner."))
        assert rep["n_missing"] == n_reader == 17 * TINY["n_layer"] + 5
        assert rep["unexpected_by_prefix"] == {"history_encoder": n_he, "query_refiner": n_qr}
        assert rep["n_unexpected"] == n_he + n_qr and rep["ckpt_epoch"] == 19
        vs = v7.state_dict()
        for k, t in sac.state_dict().items():
            if not k.startswith("history_reader."):
                assert torch.equal(t, vs[k]), k
        rep_v7 = factory.load_v7_init(tiny_model("v7", seed=3), p)
        assert rep_v7["n_missing"] == 0 and rep_v7["n_unexpected"] == 0
        bad = dict(v7.state_dict()); bad["feature_adapter.extra"] = torch.zeros(1)
        pb = _save({"model": bad}, d, "bad.pt")
        for m in (tiny_model("sisa_sac"), tiny_model("v7")):
            try:
                factory.load_v7_init(m, pb)
            except RuntimeError:
                pass
            else:
                raise AssertionError("unexpected non-history key accepted")


def test_load_for_eval_roundtrip():
    sac = tiny_model("sisa_sac", seed=4).eval()
    arch = {"history_path": "sisa_sac", "reader": dict(TINY, attn_impl="triton_fused")}
    inp = replay_inputs()
    with tempfile.TemporaryDirectory() as d:
        p = _save({"model": sac.state_dict(), "arch": arch}, d, "sac.pt")
        m, info = factory.load_for_eval(p, "cpu", builder=tiny_builder)
        assert info["strict"] and not info["legacy"] and info["arch"]["reader"]["attn_impl"] == "auto"
        assert info["attn_impl_resolved"] == "torch"
        with torch.no_grad():
            assert torch.equal(m.forward_replay(**inp)["anomaly_logit"], sac.forward_replay(**inp)["anomaly_logit"])
        p2 = _save({"model": sac.state_dict()}, d, "sac_noarch.pt")
        try:
            factory.load_for_eval(p2, "cpu", builder=tiny_builder)
        except RuntimeError:
            pass
        else:
            raise AssertionError("reader checkpoint without arch was loaded as v7")
        v7 = tiny_model("v7", seed=5)
        p3 = _save({"model": v7.state_dict()}, d, "v7_legacy.pt")
        m3, info3 = factory.load_for_eval(p3, "cpu", builder=tiny_builder)
        assert info3["legacy"] and not info3["strict"] and info3["n_missing"] == 0


def _args(**kw):
    base = dict(history_path="sisa_sac", reader_preset="A", attn_impl="torch", reader_tokens="T1",
                reader_day_offset=False, sisa_check_mode="sync", freeze_encoders=False, grad_accum=1,
                slot_dropout=0.0, summary_json=None, reset_history=True, batch=4, ckpt=None)
    base.update(kw)
    return Namespace(**base)


def test_setup_model_recipe_paths():
    reinit = trainer_reinit()
    v7 = tiny_model("v7", seed=6)
    vs = v7.state_dict()
    orig = ftc.build_model
    ftc.build_model = tiny_builder
    try:
        with tempfile.TemporaryDirectory() as d:
            p = _save({"model": vs}, d, "v7tiny.pt")
            m, rep = ftc.setup_model(_args(ckpt=p), "cpu", reinit)
            import sisa
            assert sisa.backends.get_check_mode() == "sync"
            assert rep["reset"] == ["history_reader:reset_parameters(SAC init)", "heads:reinit"]
            assert rep["attn_impl_resolved"] == "torch" and rep["load"]["n_unexpected"] > 0
            sd = m.state_dict()
            assert all(torch.equal(sd[k], vs[k]) for k in sd if k.startswith(("feature_adapter.", "hourslot_encoder.")))
            assert not torch.equal(sd["heads.head_anomaly.0.weight"], vs["heads.head_anomaly.0.weight"])
            assert torch.all(sd["heads.head_anomaly.0.bias"] == 0)
            assert torch.all(m.history_reader.layers[0].attn.forget_proj.bias == 4)
            mv, repv = ftc.setup_model(_args(history_path="v7", ckpt=p), "cpu", reinit)
            assert repv["reset"] == ["history_encoder:reinit", "query_refiner:reinit", "heads:reinit"]
            sv = mv.state_dict()
            assert torch.all(sv["history_encoder.norm.weight"] == 1) and torch.all(sv["query_refiner.blocks.0.ffn.w1.bias"] == 0)
            assert all(torch.equal(sv[k], vs[k]) for k in sv if k.startswith("hourslot_encoder."))
            mf, repf = ftc.setup_model(_args(ckpt=p, freeze_encoders=True), "cpu", reinit)
            assert not any(q.requires_grad for q in mf.hourslot_encoder.parameters())
            assert all(q.requires_grad for q in mf.history_reader.parameters())
            os.environ["RG_BACKBONE"] = "transformer"
            try:
                ftc.setup_model(_args(ckpt=p), "cpu", reinit)
            except RuntimeError as e:
                assert "RG_BACKBONE" in str(e)
            else:
                raise AssertionError("RG_BACKBONE accepted")
            finally:
                os.environ.pop("RG_BACKBONE", None)
    finally:
        ftc.build_model = orig


def test_grad_accum_matches_full_batch():
    m = tiny_model("sisa_sac", seed=7).train()
    inp = replay_inputs(B=4, seed=3)
    yt = torch.tensor([0.0, 1.0, 1.0, 0.0])
    bce = torch.nn.BCEWithLogitsLoss()
    hn = inp.pop("history_features_norm")
    out = m.forward_replay(history_features_norm=hn, **inp)
    loss = bce(out["anomaly_logit"].squeeze(-1), yt)
    m.zero_grad(set_to_none=True); loss.backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    loss2 = ftc.accum_backward(m, bce, hn, inp, yt, 2)
    g2 = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert set(g1) == set(g2) and abs(float(loss) - float(loss2)) < 1e-5
    for n in g1:
        assert torch.allclose(g1[n], g2[n], rtol=1e-4, atol=1e-6), (n, float((g1[n] - g2[n]).abs().max()))


def test_slot_dropout_helper():
    kw = {"history_mask": torch.ones(64, 90)}
    gen = ftc.make_slot_dropout_gen(0)
    ftc.apply_slot_dropout(kw, 0.999, gen)
    assert torch.all(kw["history_mask"].sum(1) >= 1)
    a = ftc.apply_slot_dropout({"history_mask": torch.ones(4, 90)}, 0.3, ftc.make_slot_dropout_gen(1))["history_mask"]
    b = ftc.apply_slot_dropout({"history_mask": torch.ones(4, 90)}, 0.3, ftc.make_slot_dropout_gen(1))["history_mask"]
    assert torch.equal(a, b) and 0 < float(a.mean()) < 1


def test_sac_diag_at_init():
    m = tiny_model("sisa_sac", seed=8)
    diag = ftc.sac_diag(m, replay_inputs())
    assert len(diag) == TINY["n_layer"]
    for row in diag:
        assert row["L"] == 94 and row["mean_abs_ssm"] == 0.0 and row["W_C_fro"] == 0.0   # W_C = 0 at init
        assert row["mean_abs_content"] > 0 and row["mean_abs_forget"] > 0
        assert 0.01 < row["forget_per_token"] < 0.03                                    # -logsigmoid(4) = 0.018
    assert ftc.sac_diag(tiny_model("v7"), replay_inputs()) is None


def test_check_writable():
    with tempfile.TemporaryDirectory() as d:
        ftc.check_writable(os.path.join(d, "a", "b", "x.pt"))
        assert os.path.isdir(os.path.join(d, "a", "b"))
        ro = os.path.join(d, "ro")
        os.makedirs(ro)
        os.chmod(ro, 0o500)
        try:
            if os.access(ro, os.W_OK):                         # running as root: chmod does not bind
                return
            try:
                ftc.check_writable(os.path.join(ro, "x.pt"))
            except SystemExit as e:
                assert "not writable" in str(e)
            else:
                raise AssertionError("read-only dir accepted")
        finally:
            os.chmod(ro, 0o700)


def test_arch_from_args():
    a = ftc.arch_from_args(_args())
    assert a == {"history_path": "sisa_sac", "reader": dict(factory.READER_PRESETS["A"], attn_impl="torch")}
    a2 = ftc.arch_from_args(_args(reader_tokens="T2", reader_day_offset=True))
    assert a2["reader"]["today_tokens"] == "minutes" and a2["reader"]["use_day_offset"] is True
    assert ftc.arch_from_args(_args(history_path="v7")) == {"history_path": "v7"}
    for bad in (_args(history_path="v7", reader_tokens="T2"), _args(grad_accum=3)):
        try:
            ftc.validate_args(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


def test_v7_path_stdout_is_july_literal():
    """v7 path: setup_model prints nothing and the [reset-history] line is July's text; sisa_sac keeps its lines."""
    import contextlib
    import io

    reinit = trainer_reinit()
    v7 = tiny_model("v7", seed=9)
    orig = ftc.build_model
    ftc.build_model = tiny_builder
    try:
        with tempfile.TemporaryDirectory() as d:
            p = _save({"model": v7.state_dict()}, d, "v7tiny.pt")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _, repv = ftc.setup_model(_args(history_path="v7", ckpt=p), "cpu", reinit)
            assert buf.getvalue() == "", buf.getvalue()
            july = "[reset-history] re-init history_encoder+query_refiner+heads"
            assert ftc.reset_message(repv, july) == july
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _, reps = ftc.setup_model(_args(ckpt=p), "cpu", reinit)
            assert buf.getvalue().startswith("[setup] history_path=sisa_sac")
            assert ftc.reset_message(reps, july) == \
                "[reset-history] history_reader:reset_parameters(SAC init) + heads:reinit"
            assert ftc.reset_message(reps, july, "[x] {} (kept)") == \
                "[x] history_reader:reset_parameters(SAC init) + heads:reinit (kept)"
    finally:
        ftc.build_model = orig


def _verify_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_p2sac_under_test", str(ROOT / "scripts" / "verify_p2sac.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verify_v6_switches_on_the_ssm_term_and_restores():
    """V6 pass 1 (W_C == 0) sees exactly-zero SSM-only grads; pass 2 (W_C ~ N(0,.02)) makes them non-zero and
    W_C is restored afterwards. torch vs torch here: only the code path (no Triton on CPU)."""
    vp = _verify_module()
    m = tiny_model("sisa_sac", seed=10).eval()
    kw, y = vp.random_replay_batch("cpu")
    C = vp.Checks()
    out = vp.v6_backend(C, m, kw, y, "cpu", impls=("torch", "torch"))
    assert C.ok, [r for r in C.rows if r["ok"] is False]
    for g in vp.SSM_ONLY:
        assert out["init"]["grads"][g]["norm_ref"] == 0.0, g
        assert out["wc_on"]["grads"][g]["norm_ref"] > 0.0, g
    assert set(out["wc_on"]["grads"]) == {"W_C", "W_B", "theta_proj", "lambda_raw", "alpha_proj", "rest", "all"}
    assert min(out["wc_on"]["ssm_over_content"]) > vp.V6_MIN_SSM_RATIO
    assert all(torch.all(layer.attn.W_C.weight == 0) for layer in m.history_reader.layers)


def test_verify_parity_ckpt_mode():
    """--parity-ckpt (plan risk 12): a trained-like sisa_sac checkpoint (W_C != 0) is compared; v7 is skipped."""
    vp = _verify_module()
    sac = tiny_model("sisa_sac", seed=11)
    with torch.no_grad():
        for layer in sac.history_reader.layers:
            layer.attn.W_C.weight.normal_(std=0.02)
    arch = {"history_path": "sisa_sac", "reader": dict(TINY, attn_impl="triton_fused")}
    with tempfile.TemporaryDirectory() as d:
        p_sac = _save({"model": sac.state_dict(), "arch": arch}, d, "sac.pt")
        p_v7 = _save({"model": tiny_model("v7", seed=12).state_dict()}, d, "v7.pt")
        C = vp.Checks()
        batches = [vp.random_replay_batch("cpu", seed=s) for s in (0, 1)]
        res = vp.parity_ckpts(C, [p_sac, p_v7], "cpu", batches, impls=("torch", "torch"), builder=tiny_builder)
    assert C.ok and len(res) == 1 and res[0]["ok"] and res[0]["n"] == 8
    assert min(res[0]["ssm_over_content"]) > 0.0 and res[0]["deployment_gap"]["max_d_score"] == 0.0
    assert any(r["ok"] is None and "not a sisa_sac checkpoint" in r["name"] for r in C.rows)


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
