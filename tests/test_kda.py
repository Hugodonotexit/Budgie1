"""CPU tests of the KDA branch (lin_rule="kda", Kimi Delta Attention, 2026-12-05): the chunked recurrence against its
token-by-token fp64 reference (outputs, state and gradients, with document starts inside chunks and a carried state),
equal channels == Gated DeltaNet, the per-token cap KDA_LAM_MAX, a Gated DeltaNet model converted to KDA, decays the
model really produces (random a_up), cached decoding and the configuration round trip. Ported from the development
scripts gdn_v100/kda/test_kda.py."""

import json
import math

import pytest
import torch
from torch.nn import functional as F

from budgie import BudgieCache, BudgieConfig, BudgieForCausalLM
from budgie import retention
from budgie.retention import (KDA_LAM_MAX, document_positions, gated_delta_chunked, gated_delta_reference, kda_chunked,
                              kda_reference)
from test_model import tiny_model, tokens

GATE = ("a_down.weight", "a_up.weight", "a_up.bias")


def inputs(B, T, H, dk, dv, starts=(), seed=0, low=-7.0, high=-0.3):
    """Normalized q, k, random v, per-channel decays exp(U(low, high)) per token, beta, doc_pos (fp64)."""
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dk, generator=g, dtype=torch.float64), dim=-1)
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    lam = torch.exp(torch.empty(B, T, H, dk, dtype=torch.float64).uniform_(low, high, generator=g))
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g, dtype=torch.float64))
    is_bos = torch.zeros(B, T, dtype=torch.bool)
    for b, t in starts:
        is_bos[b, t] = True
    return q, k, v, lam, beta, document_positions(is_bos)


def run(fn, tensors, dp, seed=3):
    """fn(q, k, v, lam, beta, dp, S0) -> (outputs, state, gradients of q k v lam beta S0) for a fixed random loss."""
    leaves = [t.detach().clone().requires_grad_() for t in tensors]
    o, S = fn(*leaves[:5], dp, leaves[5])
    g = torch.Generator().manual_seed(seed)
    loss = (o * torch.randn(o.shape, generator=g, dtype=o.dtype)).sum() + (S * torch.randn(S.shape, generator=g, dtype=S.dtype)).sum()
    loss.backward()
    return o.detach(), S.detach(), [t.grad for t in leaves]


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("chunk", [1, 7, 16, 45, 64])
def test_chunked_matches_reference_with_documents_and_carried_state(chunk):
    B, T, H, dk, dv = 2, 45, 3, 8, 6
    q, k, v, lam, beta, dp = inputs(B, T, H, dk, dv, starts=[(0, 0), (0, 20), (1, 31), (1, 33)])
    S0 = torch.randn(B, H, dk, dv, generator=torch.Generator().manual_seed(9), dtype=torch.float64) * 0.3
    ref = run(kda_reference, (q, k, v, lam, beta, S0), dp)
    out = run(lambda *a: kda_chunked(*a, chunk=chunk), (q, k, v, lam, beta, S0), dp)
    assert (out[0] - ref[0]).abs().max() < 1e-10
    assert (out[1] - ref[1]).abs().max() < 1e-10
    for name, a, b in zip(("q", "k", "v", "lam", "beta", "S0"), out[2], ref[2]):
        assert rel(a, b) < 1e-9, name


def test_chunked_fp32_and_near_the_cap():
    """fp32 at chunk 128 with half the channels at 1.0 per token for whole chunks (factors up to ~e^64): finite and
    close to the fp64 reference."""
    q, k, v, _, beta, dp = inputs(1, 300, 2, 16, 8, starts=[(0, 0)], seed=9)
    lam = torch.full((1, 300, 2, 16), 1.0, dtype=torch.float64)
    lam[..., ::2] = 1e-3
    o_ref, S_ref = kda_reference(q, k, v, lam, beta, dp)
    o, S = kda_chunked(*(t.float() for t in (q, k, v, lam, beta)), dp, chunk=128)
    assert torch.isfinite(o).all() and torch.isfinite(S).all()
    assert rel(o.double(), o_ref) < 1e-5 and rel(S.double(), S_ref) < 1e-5


def test_equal_channels_are_gated_deltanet():
    B, T, H, dk, dv = 2, 45, 3, 8, 6
    q, k, v, _, beta, dp = inputs(B, T, H, dk, dv, starts=[(0, 0), (0, 20), (1, 31)])
    g = torch.Generator().manual_seed(5)
    lam_h = torch.exp(torch.empty(B, T, H, dtype=torch.float64).uniform_(-7, -0.3, generator=g))
    lam_c = lam_h[..., None].expand(B, T, H, dk)
    S0 = torch.randn(B, H, dk, dv, generator=g, dtype=torch.float64) * 0.3
    pairs = [(gated_delta_reference(q, k, v, lam_h, beta, dp, S0), kda_reference(q, k, v, lam_c, beta, dp, S0)),
             (gated_delta_chunked(q, k, v, lam_h, beta, dp, S0, chunk=16), kda_chunked(q, k, v, lam_c, beta, dp, S0, chunk=16))]
    for (o_g, S_g), (o_k, S_k) in pairs:
        assert (o_g - o_k).abs().max() < 1e-12 and (S_g - S_k).abs().max() < 1e-12


def test_decay_is_capped_at_kda_lam_max():
    assert KDA_LAM_MAX == 1.25
    B, T, H, dk, dv = 2, 40, 2, 8, 4
    q, k, v, lam, beta, dp = inputs(B, T, H, dk, dv, starts=[(1, 13)], seed=4, low=-6.0, high=1.5)   # up to e^1.5 = 4.5
    over = lam > KDA_LAM_MAX
    assert over.any() and (~over).any()
    S0 = torch.zeros(B, H, dk, dv, dtype=torch.float64)
    out = run(lambda *a: kda_chunked(*a, chunk=16), (q, k, v, lam, beta, S0), dp)
    capped = run(kda_reference, (q, k, v, lam.clamp(max=KDA_LAM_MAX), beta, S0), dp)
    uncapped = run(kda_reference, (q, k, v, lam, beta, S0), dp)
    assert (out[0] - capped[0]).abs().max() < 1e-10           # the chunked form caps; the reference does not
    assert (out[0] - uncapped[0]).abs().max() > 1e-6
    dlam = out[2][3]
    assert (dlam[over] == 0).all() and dlam[~over].abs().max() > 0
    assert rel(dlam[~over], capped[2][3][~over]) < 1e-9


def _random_gdn(seed=3):
    """A tiny Gated DeltaNet model with a trained-looking per-head gate (decays below the cap)."""
    model = tiny_model(lin_rule="gated_delta", seed=seed, lin_half_life_range=(16, 256))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for br in model.model.branches:
            br.a_proj.weight.copy_(torch.randn(br.a_proj.weight.shape, generator=g) * 0.05)
            br.dt_bias.copy_(torch.randn(br.dt_bias.shape, generator=g) * 0.5)
    return model


def _converted(gdn, rank=4, seed=0):
    """gdn converted to KDA as convert_kda.py does: same weights, a_down random, a_up zero."""
    cfg = gdn.config.to_dict()
    cfg.update(lin_rule="kda", lin_gate_rank=rank)
    kda = BudgieForCausalLM(BudgieConfig.from_dict(cfg)).eval()
    missing, unexpected = kda.load_state_dict(gdn.state_dict(), strict=False)
    assert not unexpected
    assert sorted(missing) == sorted(f"model.branches.{b}.{n}" for b in range(cfg["num_blocks"]) for n in GATE)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for br in kda.model.branches:
            br.a_down.weight.copy_(torch.randn(br.a_down.weight.shape, generator=g) * 0.2)
            br.a_up.weight.zero_()
            br.a_up.bias.zero_()
    return kda


def test_zero_a_up_converts_gated_deltanet_exactly():
    gdn = _random_gdn()
    kda = _converted(gdn)
    ids = tokens(2, 40, bos_at=[17])
    with torch.no_grad():
        a, b = gdn(input_ids=ids).logits, kda(input_ids=ids).logits
        la, lb = gdn(input_ids=ids, labels=ids).loss, kda(input_ids=ids, labels=ids).loss
    assert (a - b).abs().max() < 1e-5
    assert abs(la.item() - lb.item()) < 1e-6


def test_new_model_starts_with_a_up_at_zero():
    model = tiny_model(lin_rule="kda", lin_gate_rank=4)
    for br in model.model.branches:
        assert br.a_down.weight.shape == (model.config.hidden_size, 4)[::-1]
        assert br.a_up.weight.shape == (model.config.lin_heads * model.config.lin_head_dim, 4)
        assert br.a_up.weight.abs().max() == 0 and br.a_up.bias.abs().max() == 0
        assert br.a_down.weight.abs().max() > 0


def test_model_decays_with_random_a_up_match_the_reference(monkeypatch):
    """The decays the model really computes (per channel, from a random a_up): through the chunked form they give the
    token reference's outputs and state, and they are lam_h * softplus(x + a_up(a_down(u))) / ln 2 with x per head."""
    kda = _converted(_random_gdn(seed=5), seed=1)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for br in kda.model.branches:
            br.a_up.weight.copy_(torch.randn(br.a_up.weight.shape, generator=g) * 0.5)
            br.a_up.bias.copy_(torch.randn(br.a_up.bias.shape, generator=g) * 0.5)
    calls = []
    real = retention.kda_chunked

    def spy(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64):
        calls.append([t.detach().clone() if torch.is_tensor(t) else t for t in (q, k, v, lam, beta, doc_pos, S_init)])
        return real(q, k, v, lam, beta, doc_pos, S_init, chunk)

    monkeypatch.setattr(retention, "kda_chunked", spy)
    ids = tokens(2, 37, bos_at=[11, 12, 30])
    with torch.no_grad():
        kda(input_ids=ids)
    assert len(calls) == kda.config.num_blocks
    for q, k, v, lam, beta, dp, S0 in calls:
        assert lam.dim() == 4
        assert (lam.std(-1) > 1e-4).any()                                   # the channels of a head really differ
        o_c, S_c = real(*(t.double() for t in (q, k, v, lam, beta)), dp, None, kda.config.lin_chunk)
        o_r, S_r = kda_reference(*(t.double() for t in (q, k, v, lam.clamp(max=KDA_LAM_MAX), beta)), dp)
        assert (o_c - o_r).abs().max() < 1e-10 and (S_c - S_r).abs().max() < 1e-10
    # the formula, for the first block (its branch reads the embedding output)
    br = kda.model.branches[0]
    captured = {}
    h = br.a_up.register_forward_hook(lambda m, i, o: captured.update(aup=o.detach()))
    h2 = br.a_proj.register_forward_hook(lambda m, i, o: captured.update(x=o.detach()))
    calls.clear()
    with torch.no_grad():
        kda(input_ids=ids)
    h.remove()
    h2.remove()
    B, T = ids.shape
    H, dk = kda.config.lin_heads, kda.config.lin_head_dim
    lam_h = math.log(2) / br._half_life_at(ids.device)
    x = captured["x"].float() + br.dt_bias.float()
    want = lam_h[:, None] * F.softplus(x[..., None] + captured["aup"].view(B, T, H, dk).float()) / math.log(2)
    assert (calls[0][3] - want).abs().max() < 1e-6


def test_cached_decoding_matches_full_forward():
    kda = _converted(_random_gdn(seed=7), seed=2)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for br in kda.model.branches:
            br.a_up.weight.copy_(torch.randn(br.a_up.weight.shape, generator=g) * 0.5)
            br.a_up.bias.copy_(torch.randn(br.a_up.bias.shape, generator=g) * 0.5)
    ids = tokens(2, 40, bos_at=[0, 17])
    with torch.no_grad():
        full = kda(input_ids=ids).logits
        cache = BudgieCache(kda.config)
        steps = [kda(input_ids=ids[:, :13], past_key_values=cache, use_cache=True).logits]
        for t in range(13, ids.shape[1]):
            steps.append(kda(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True).logits)
    assert (torch.cat(steps, 1) - full).abs().max() < 1e-4


def test_config_round_trip(tmp_path):
    kda = tiny_model(lin_rule="kda", lin_gate_rank=4)
    kda.save_pretrained(tmp_path / "kda")
    saved = json.loads((tmp_path / "kda" / "config.json").read_text())
    assert saved["lin_rule"] == "kda" and saved["lin_gate_rank"] == 4
    back = BudgieForCausalLM.from_pretrained(tmp_path / "kda").eval()
    assert back.config.lin_rule == "kda" and back.config.lin_gate_rank == 4
    for name, p in kda.state_dict().items():
        assert torch.equal(p, back.state_dict()[name]), name
    gdn = tiny_model(lin_rule="gated_delta")
    gdn.config.save_pretrained(tmp_path / "gdn")
    assert "lin_gate_rank" not in json.loads((tmp_path / "gdn" / "config.json").read_text())
    assert BudgieConfig.from_pretrained(tmp_path / "gdn").lin_gate_rank == 64           # the default when absent
    with pytest.raises(ValueError):
        tiny_model(lin_rule="kdx")
