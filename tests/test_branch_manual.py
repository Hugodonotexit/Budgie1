"""The linear branch's hand-written backward paths (BUDGIE_BRANCH_MANUAL): gated_delta_manual.GatedDeltaChunks and
kda_manual.KDAChunks against autograd through the chunked forms and the token-by-token fp64 references, on the CPU in
fp64. Outputs, final state and the gradients of q, k, v, lam, beta and the carried-in state; normalized inputs (eps
None) and raw projections normalized inside (eps); document starts inside chunks, a leftover partial chunk, KDA decays
above the cap; torch.autograd.gradcheck of both Functions. Ported from the development scripts
gdn_v100/kda/test_kda_manual.py.

What needs CUDA is not tested here: the Triton state scan (BUDGIE_BRANCH_SCAN=triton, tests/test_state_scan.py),
torch.compile of the pieces (BUDGIE_BRANCH_COMPILE) and the fused kernels (BUDGIE_BRANCH_FUSED), which are not in this
repository. On the CPU the manual paths take the plain loop scan and run uncompiled."""

import pytest
import torch
from torch.nn import functional as F

from budgie import gated_delta_manual, kda_manual
from budgie.retention import (KDA_LAM_MAX, document_positions, gated_delta_chunked, gated_delta_reference, kda_chunked,
                              kda_reference)

B, T, H, DK, DV = 2, 45, 3, 8, 6


def data(per_channel, seed=1, T=T, H=H, dk=DK, dv=DV, starts=((0, 0), (0, 20), (1, 31)), high=-0.3):
    """Raw (unnormalized) q, k, v, decays exp(U(-7, high)), beta, a carried state, doc_pos, and loss weights."""
    g = torch.Generator().manual_seed(seed)
    qr = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64)
    kr = torch.randn(B, T, H, dk, generator=g, dtype=torch.float64)
    v = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    shape = (B, T, H, dk) if per_channel else (B, T, H)
    lam = torch.exp(torch.empty(shape, dtype=torch.float64).uniform_(-7, high, generator=g))
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g, dtype=torch.float64))
    S0 = torch.randn(B, H, dk, dv, generator=g, dtype=torch.float64) * 0.3
    is_bos = torch.zeros(B, T, dtype=torch.bool)
    for b, t in starts:
        is_bos[b, t] = True
    go = torch.randn(B, T, H, dv, generator=g, dtype=torch.float64)
    gS = torch.randn(B, H, dk, dv, generator=g, dtype=torch.float64)
    return (qr, kr, v, lam, beta, S0), document_positions(is_bos), (go, gS)


def run(fn, tensors, dp, weights, raw):
    """fn(q, k, v, lam, beta, dp, S0) with q, k normalized by autograd (raw False) or handed over raw (raw True).
    Returns [o, S, dq, dk, dv, dlam, dbeta, dS0], the gradients with respect to the RAW q, k."""
    xs = [t.clone().requires_grad_() for t in tensors]
    q, k = (xs[0], xs[1]) if raw else (F.normalize(xs[0], dim=-1, eps=1e-6), F.normalize(xs[1], dim=-1, eps=1e-6))
    o, S = fn(q, k, xs[2], xs[3], xs[4], dp, xs[5])
    ((o * weights[0]).sum() + (S * weights[1]).sum()).backward()
    return [o.detach(), S.detach()] + [x.grad for x in xs]


def worst(a, b):
    return max(((x - y).abs().max() / y.abs().max().clamp_min(1e-30)).item() for x, y in zip(a, b))


@pytest.mark.parametrize("chunk", [16, 128])
def test_gated_delta_manual_matches_autograd_and_reference(chunk):
    tensors, dp, w = data(per_channel=False)
    ref = run(lambda *a: gated_delta_chunked(*a[:6], a[6], chunk=chunk), tensors, dp, w, raw=False)
    tok = run(gated_delta_reference, tensors, dp, w, raw=False)
    assert worst(ref, tok) < 1e-9
    man = run(lambda *a: gated_delta_manual.gated_delta_chunked_raw(*a, chunk=chunk, eps=None), tensors, dp, w, raw=False)
    assert worst(man, ref) < 1e-9
    raw = run(lambda *a: gated_delta_manual.gated_delta_chunked_raw(*a, chunk=chunk, eps=1e-6), tensors, dp, w, raw=True)
    assert worst(raw, ref) < 1e-9


@pytest.mark.parametrize("chunk", [16, 128])
def test_kda_manual_matches_autograd_and_reference(chunk):
    tensors, dp, w = data(per_channel=True, high=0.4)                 # some decays above the cap 1.25
    assert (tensors[3] > KDA_LAM_MAX).any()
    ref = run(lambda *a: kda_chunked(*a[:6], a[6], chunk=chunk), tensors, dp, w, raw=False)
    capped = (*tensors[:3], tensors[3].clamp(max=KDA_LAM_MAX), *tensors[4:])
    tok = run(kda_reference, capped, dp, w, raw=False)
    assert worst(ref[:2], tok[:2]) < 1e-9
    man = run(lambda *a: kda_manual.kda_chunked_manual(*a, chunk=chunk), tensors, dp, w, raw=False)
    assert worst(man, ref) < 1e-9
    raw = run(lambda *a: kda_manual.kda_chunked_manual(*a, chunk=chunk, eps=1e-6), tensors, dp, w, raw=True)
    assert worst(raw, ref) < 1e-9
    dlam = man[5]
    assert (dlam[tensors[3] > KDA_LAM_MAX] == 0).all()               # the cap's gradient, as autograd's clamp


def test_kda_manual_long_sequence_at_chunk_128():
    """Several full 128-token chunks plus a remainder, a document start mid-chunk, the stage-4 chunk size."""
    tensors, dp, w = data(per_channel=True, seed=4, T=300, H=2, dk=16, dv=8, starts=((0, 0), (0, 150), (1, 77)))
    ref = run(lambda *a: kda_chunked(*a[:6], a[6], chunk=128), tensors, dp, w, raw=False)
    man = run(lambda *a: kda_manual.kda_chunked_manual(*a, chunk=128), tensors, dp, w, raw=False)
    assert worst(man, ref) < 1e-9


def test_kda_manual_with_equal_channels_is_the_gated_delta_manual():
    tensors, dp, w = data(per_channel=False, seed=6)
    lam_c = tensors[3][..., None].expand(B, T, H, DK).contiguous()
    gd = run(lambda *a: gated_delta_manual.gated_delta_chunked_raw(*a, chunk=16, eps=1e-6), tensors, dp, w, raw=True)
    kd = run(lambda *a: kda_manual.kda_chunked_manual(*a, chunk=16, eps=1e-6), (*tensors[:3], lam_c, *tensors[4:]),
             dp, w, raw=True)
    assert worst(kd[:5], gd[:5]) < 1e-10
    assert (kd[5].sum(-1) - gd[5]).abs().max() < 1e-10                # d/d lam_h = sum over the channels
    assert worst(kd[6:], gd[6:]) < 1e-10


def _chunks(per_channel, eps):
    """Small chunked inputs for gradcheck: [B, n, L, H, d], doc_pos [B, n, L] with a start inside a chunk."""
    g = torch.Generator().manual_seed(11)
    b, n, L, h, dk, dv = 1, 2, 4, 2, 3, 2
    q = torch.randn(b, n, L, h, dk, generator=g, dtype=torch.float64)
    k = torch.randn(b, n, L, h, dk, generator=g, dtype=torch.float64)
    if eps is None:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    v = torch.randn(b, n, L, h, dv, generator=g, dtype=torch.float64)
    shape = (b, n, L, h, dk) if per_channel else (b, n, L, h)
    lam = torch.exp(torch.empty(shape, dtype=torch.float64).uniform_(-4, 0, generator=g))
    beta = torch.sigmoid(torch.randn(b, n, L, h, generator=g, dtype=torch.float64))
    S = torch.randn(b, h, dk, dv, generator=g, dtype=torch.float64) * 0.3
    is_bos = torch.zeros(b, n * L, dtype=torch.bool)
    is_bos[0, 2] = True
    dp = document_positions(is_bos).view(b, n, L)
    return [t.requires_grad_() for t in (q, k, v, lam, beta, S)], dp


@pytest.mark.parametrize("eps", [None, 1e-6])
@pytest.mark.parametrize("fn, per_channel", [(gated_delta_manual.GatedDeltaChunks, False), (kda_manual.KDAChunks, True)],
                         ids=["gated_delta", "kda"])
def test_gradcheck(fn, per_channel, eps):
    (q, k, v, lam, beta, S), dp = _chunks(per_channel, eps)
    f = lambda q, k, v, lam, beta, S: fn.apply(q, k, v, dp, lam, beta, S, eps)
    assert torch.autograd.gradcheck(f, (q, k, v, lam, beta, S), eps=1e-6, atol=1e-7, rtol=1e-5)


def test_manual_paths_run_on_the_cpu_without_triton_or_compile():
    """On the CPU the scan is the plain loop and nothing is compiled, whatever the environment switches say."""
    M = torch.randn(1, 3, 2, 4, 4, dtype=torch.float64)
    N = torch.randn(1, 3, 2, 4, 5, dtype=torch.float64)
    S0 = torch.randn(1, 2, 4, 5, dtype=torch.float64)
    for reverse in (False, True):
        states, S = gated_delta_manual._scan(M, N, S0, reverse)
        want, Sw = [None] * 3, S0
        for c in (range(2, -1, -1) if reverse else range(3)):
            want[c] = Sw
            Sw = (M[:, c].transpose(-1, -2) if reverse else M[:, c]) @ Sw + N[:, c]
        assert torch.allclose(states, torch.stack(want, 1)) and torch.allclose(S, Sw)
    assert gated_delta_manual._impl("fwd_a", False) is gated_delta_manual._fwd_a
    assert kda_manual._impl("bwd_b", False) is kda_manual._bwd_b
