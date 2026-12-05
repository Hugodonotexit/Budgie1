"""state_scan.py (the Triton kernel for the branch's chunk-to-chunk state recurrence, BUDGIE_BRANCH_SCAN=triton)
against a plain loop in fp64, forward and reverse, with and without the transpose. Needs CUDA and Triton; skipped
without them. Also the manual Gated DeltaNet path with the Triton scan against the same path with the loop scan."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def loop_scan(M, N, S0, reverse, transpose):
    """states[:, c] = S before chunk c; S = Mc S + N_c, chunks in order (or backwards), Mc = M_c (or M_c^T)."""
    n = M.shape[1]
    states, S = [None] * n, S0
    for c in (range(n - 1, -1, -1) if reverse else range(n)):
        states[c] = S
        Mc = M[:, c].transpose(-1, -2) if transpose else M[:, c]
        S = Mc @ S + N[:, c]
    return torch.stack(states, 1), S


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("K, V", [(16, 16), (64, 32), (128, 128)])
def test_state_scan_matches_a_loop(reverse, transpose, K, V):
    pytest.importorskip("triton")
    from budgie.state_scan import state_scan
    g = torch.Generator().manual_seed(0)
    B, n, H = 2, 9, 3
    M = torch.randn(B, n, H, K, K, generator=g) * (0.1 / K ** 0.5) + 0.9 * torch.eye(K)
    N = torch.randn(B, n, H, K, V, generator=g)
    S0 = torch.randn(B, H, K, V, generator=g)
    want_states, want_S = loop_scan(M.double(), N.double(), S0.double(), reverse, transpose)
    states, S = state_scan(M.cuda(), N.cuda(), S0.cuda(), reverse=reverse, transpose=transpose)
    scale = want_states.abs().max()
    assert (states.cpu().double() - want_states).abs().max() / scale < 1e-5
    assert (S.cpu().double() - want_S).abs().max() / want_S.abs().max() < 1e-5


def test_manual_gated_delta_with_the_triton_scan(monkeypatch):
    pytest.importorskip("triton")
    from torch.nn import functional as F

    from budgie import gated_delta_manual
    from budgie.retention import document_positions
    g = torch.Generator().manual_seed(1)
    B, T, H, dk, dv = 1, 256, 2, 32, 32
    q, k = (F.normalize(torch.randn(B, T, H, dk, generator=g), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, dv, generator=g)
    lam = torch.rand(B, T, H, generator=g) * 0.1
    beta = torch.rand(B, T, H, generator=g)
    is_bos = torch.zeros(B, T, dtype=torch.bool)
    is_bos[0, 100] = True
    dp = document_positions(is_bos).cuda()
    outs = []
    for triton_scan in (False, True):
        monkeypatch.setattr(gated_delta_manual, "SCAN_TRITON", triton_scan)
        xs = [t.cuda().requires_grad_() for t in (q, k, v, lam, beta)]
        o, S = gated_delta_manual.gated_delta_chunked_raw(*xs, dp, None, chunk=64, eps=None)
        (o.square().sum() + S.square().sum()).backward()
        outs.append([o.detach(), S.detach()] + [x.grad for x in xs])
    for a, b in zip(*outs):
        assert ((a - b).abs().max() / b.abs().max()).item() < 1e-4
