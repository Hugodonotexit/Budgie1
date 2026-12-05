"""Gated DeltaNet chunks with a hand-written backward (2026-12-04, gdn_v100 kernel project, step 1).

Same math, arguments and results as retention._gated_delta_run_chunks (the chunked WY form, see
retention._gated_delta_chunk_terms for the notation), as one autograd.Function: the forward keeps only q, k, v, lam,
beta, doc_pos, X = [Uv | W] and the states entering each chunk; the backward recomputes the S-independent chunk terms
and applies the derivation below, instead of autograd walking ~40 recorded ops (each a pass over [B, n, H, L, L] fp32).
Matmuls take the same precision as the autograd path (retention._mm: CHUNK_MM_DTYPE operands where the forward used
them, fp32 for the state recurrence and the triangular solves).

Per chunk and head (row i, column j, L tokens; S = state entering the chunk):
    c_i = -sum_{t<=i} lam_t      r_ij = E_ij e^{c_i - c_j}  (E: j <= i, same document)
    A = tril_{-1}(beta_i r_ij (k_i.k_j))       P = r o (Q K^T)        gam_i = cont_i e^{c_i}
    [Uv | W] = X = (I + A)^{-1} [beta o V | beta gam o K]
    o = P Uv + Q_eff S,  Q_eff = gam o Q - P W
    S' = M S + N,  M = a I - Kt^T W,  N = Kt^T Uv,  Kt_j = inl_j e^{c_L - c_j} k_j,  a = cont_L e^{c_L}
Backward (dO, dS' given): dS = M^T dS' + Q_eff^T dO (sequential, reverse), then per chunk in parallel
    dQ_eff = dO S^T, dM = dS' S^T, dN = dS'
    dP = dO Uv^T - dQ_eff W^T,  dUv = P^T dO + Kt dN,  dW = -P^T dQ_eff - Kt dM,  dKt = Uv dN^T - W dM^T
    dR = (I + A)^{-T} [dUv | dW],  dA = -tril_{-1}(dR X^T)
    and the chain through R, A, P, gam, Kt, a down to q, k, v, beta and c (dlam = -reverse cumsum of dc).
"""
import torch
import torch.nn.functional as F

import os

from . import retention as _r
if False:   # never runs: transformers copies only `from .x import` modules next to a saved checkpoint (save_pretrained)
    from .state_scan import __doc__ as _state_scan_doc  # noqa: F401

# BUDGIE_BRANCH_INV=1: compute (I + A)^{-1} once by one triangular solve against I and use matmuls for X and for the
# backward's dR (instead of a solve with 256 right-hand sides in each pass); saves the [.., L, L] inverse for backward.
INVERSE = os.environ.get("BUDGIE_BRANCH_INV", "0") == "1"
SCAN_TRITON = os.environ.get("BUDGIE_BRANCH_SCAN", "") == "triton"
# BUDGIE_BRANCH_FUSED=1 (2026-12-04, gdn_v100 step 4): full 128-token chunks of 128-dim fp16 heads through the fused CUDA
# kernels (gdn_v100/fused: per-(chunk, head) WMMA kernels, build/gdn_fused.so, fp64-checked below the error of this
# path); anything else (remainder chunk, other shapes / dtypes, unaligned views, CPU) stays on GatedDeltaChunks.
FUSED = os.environ.get("BUDGIE_BRANCH_FUSED", "0") == "1"
_fused_mod = None


def _fused():
    global _fused_mod
    if _fused_mod is None:
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        # the development copy next to the package (hsa-transformers/gdn_v100/fused) first, else the repo's fused/gdn
        for path in (os.path.join(here, "..", "gdn_v100", "fused", "fused.py"), os.path.join(here, "fused", "gdn", "fused.py")):
            if os.path.exists(path):
                break
        spec = importlib.util.spec_from_file_location("budgie_gdn_fused", path)
        _fused_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_fused_mod)
        _fused_mod.load()
    return _fused_mod


def _fused_ok(q, k, v, dp, lam, beta):
    """The fused kernels' preconditions: [B, n, 128, H, 128] fp16 on CUDA, last dim contiguous, 16-byte aligned rows
    (uint4 loads), int64 document positions, fp32 lam / beta."""
    for x in (q, k, v):
        if not (x.is_cuda and x.dtype == torch.float16 and x.dim() == 5 and x.shape[2] == 128 and x.shape[4] == 128
                and x.stride(4) == 1 and x.data_ptr() % 16 == 0 and all(st % 8 == 0 for st in x.stride()[:4])):
            return False
    return dp.dtype == torch.int64 and lam.dtype == torch.float32 and beta.dtype == torch.float32


def _prep(q, k, v, dp, lam, beta):
    """The S-independent pieces both passes need, in the [B, n, H, L, .] layout."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = ((lag >= 0) & (lag < dp[..., :, None]))[:, :, None]                       # [B, n, 1, L, L]
    c = (-lam).cumsum(2).transpose(2, 3)                                              # [B, n, H, L]
    r = (c[..., :, None] - c[..., None, :]).masked_fill(~same, float("-inf")).exp()   # [B, n, H, L, L]
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)
    bT = beta.transpose(2, 3)                                                         # [B, n, H, L]
    G = _r._mm(kT, kT.transpose(-1, -2))
    QK = _r._mm(qT, kT.transpose(-1, -2))
    A = (bT[..., :, None] * r * G).tril(-1)
    P = r * QK
    cont = (dp > (i + 1))[:, :, None]                                                 # [B, n, 1, L]
    gam = c.exp() * cont
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None]
    ek = (c[..., L - 1:] - c).exp() * in_last                                         # [B, n, H, L]
    a = c[..., L - 1].exp() * cont[..., L - 1]                                        # [B, n, H]
    eye = torch.eye(L, device=dev, dtype=dt)
    return dict(c=c, r=r, qT=qT, kT=kT, vT=vT, bT=bT, G=G, QK=QK, A=A, P=P, gam=gam, ek=ek, a=a, eye=eye)


def _forward_terms(p, dv):
    rhs = torch.cat([p["bT"][..., None] * p["vT"], (p["bT"] * p["gam"])[..., None] * p["kT"]], -1)
    if INVERSE:                                     # T = (I + A)^{-1} once (128 right-hand sides), reused by the backward
        Tinv = torch.linalg.solve_triangular(p["A"] + p["eye"], p["eye"].expand_as(p["A"]), upper=False, unitriangular=True)
        X = Tinv @ rhs
    else:
        Tinv = None
        X = torch.linalg.solve_triangular(p["A"] + p["eye"], rhs, upper=False, unitriangular=True)
    Uv, W = X.split([dv, X.shape[-1] - dv], -1)
    return X, Uv, W, Tinv


def _M_Qeff(p, Uv, W):
    dk = p["kT"].shape[-1]
    Kt = p["ek"][..., None] * p["kT"]
    M = p["a"][..., None, None] * torch.eye(dk, device=Kt.device, dtype=Kt.dtype) - _r._mm(Kt.transpose(-1, -2), W)
    Q_eff = p["gam"][..., None] * p["qT"] - _r._mm(p["P"], W)
    return Kt, M, Q_eff


def _scan(M, N, S0, reverse):
    """states[:, c] = S before chunk c; S = M_c S + N_c (reverse: chunks backwards and M_c^T). Returns (states, S).
    BUDGIE_BRANCH_SCAN=triton: one Triton kernel (state_scan.py) instead of n batched matmuls."""
    if SCAN_TRITON and M.is_cuda:
        from . import state_scan
        return state_scan.state_scan(M, N, S0, reverse=reverse, transpose=reverse)
    n = M.shape[1]
    states = [None] * n
    S = S0
    for c in (range(n - 1, -1, -1) if reverse else range(n)):
        states[c] = S
        Mc = M[:, c].flatten(0, 1)
        S = torch.baddbmm(N[:, c].flatten(0, 1), Mc.transpose(-1, -2) if reverse else Mc, S.flatten(0, 1)).view_as(S)
    return torch.stack(states, 1), S


def _norm(q, k, v, eps):
    """eps None: q, k, v are already the fp32 normalized inputs. Else the raw projections: L2-normalize q, k in fp32
    (as RetentionBranch.forward does, F.normalize with this eps) and cast v."""
    if eps is None:
        return q, k, v
    up = lambda x: x.to(torch.promote_types(x.dtype, torch.float32))                  # fp16 -> fp32, fp64 stays (tests)
    return F.normalize(up(q), dim=-1, eps=eps), F.normalize(up(k), dim=-1, eps=eps), up(v)


def _norm_bwd(x, y, dy, eps):
    """Gradient through y = x / max(|x|, eps) (x raw, y normalized), returned in x's dtype."""
    n = x.to(y.dtype).norm(dim=-1, keepdim=True)
    g = torch.where(n > eps, (dy - y * (y * dy).sum(-1, keepdim=True)) / n.clamp_min(eps), dy / eps)
    return g.to(x.dtype)


def _fwd_a(q, k, v, dp, lam, beta, eps=None):
    q, k, v = _norm(q, k, v, eps)
    dv = v.shape[-1]
    p = _prep(q, k, v, dp, lam, beta)
    X, Uv, W, Tinv = _forward_terms(p, dv)
    Kt, M, Q_eff = _M_Qeff(p, Uv, W)
    N = _r._mm(Kt.transpose(-1, -2), Uv)
    O_intra = _r._mm(p["P"], Uv)
    return O_intra, Q_eff, M.contiguous(), N.contiguous(), X, Tinv


def _fwd_b(O_intra, Q_eff, prev):
    O = O_intra + _r._mm(Q_eff, prev)
    return O.transpose(2, 3).flatten(1, 2)


def _bwd_a(q, k, v, dp, lam, beta, X, dO, eps=None):
    q, k, v = _norm(q, k, v, eps)
    B, n, L, H, dk = q.shape
    dv = v.shape[-1]
    p = _prep(q, k, v, dp, lam, beta)
    Uv, W = X.split([dv, dk], -1)
    Kt, M, Q_eff = _M_Qeff(p, Uv, W)
    dO = dO.reshape(B, n, L, H, dv).transpose(2, 3)                                   # [B, n, H, L, dv]
    QdO = _r._mm(Q_eff.transpose(-1, -2), dO)                                         # [B, n, H, dk, dv]
    return M.contiguous(), QdO.contiguous()


def _bwd_b(q, k, v, dp, lam, beta, X, Tinv, prev, dSn, dO, eps=None):
    """Everything after the reverse state scan: dSn = gradient of the state after each chunk. Recomputes the chunk
    terms instead of taking them from _bwd_a (handing [.., L, L] tensors across the scan raised the peak ~0.6 GiB)."""
    qr, kr, vr = q, k, v
    q, k, v = _norm(q, k, v, eps)
    B, n, L, H, dk = q.shape
    dv = v.shape[-1]
    p = _prep(q, k, v, dp, lam, beta)
    Uv, W = X.split([dv, dk], -1)
    Kt = p["ek"][..., None] * p["kT"]
    dO = dO.reshape(B, n, L, H, dv).transpose(2, 3)
    r, bT, gam, kT, qT, vT = p["r"], p["bT"], p["gam"], p["kT"], p["qT"], p["vT"]
    dQeff = _r._mm(dO, prev.transpose(-1, -2))                                        # [B, n, H, L, dk]
    dM = dSn @ prev.transpose(-1, -2)                                                 # fp32, as the forward's baddbmm
    PT = p["P"].transpose(-1, -2)
    dP = _r._mm(dO, Uv.transpose(-1, -2)) - _r._mm(dQeff, W.transpose(-1, -2))
    dUv = _r._mm(PT, dO) + _r._mm(Kt, dSn)
    dW = -_r._mm(PT, dQeff) - _r._mm(Kt, dM)
    dKt = _r._mm(Uv, dSn.transpose(-1, -2)) - _r._mm(W, dM.transpose(-1, -2))
    dgam = (dQeff * qT).sum(-1)
    da = dM.diagonal(dim1=-2, dim2=-1).sum(-1)
    dX = torch.cat([dUv, dW], -1)
    if Tinv is not None:
        dR = Tinv.transpose(-1, -2) @ dX
    else:
        dR = torch.linalg.solve_triangular((p["A"] + p["eye"]).transpose(-1, -2), dX, upper=True, unitriangular=True)
    dA = -(dR @ X.transpose(-1, -2)).tril(-1)                                         # fp32, as solve_triangular's backward
    dRv, dRw = dR.split([dv, dk], -1)
    Rwk = (dRw * kT).sum(-1)
    dvT = bT[..., None] * dRv
    dbeta = (dRv * vT).sum(-1) + gam * Rwk + (dA * r * p["G"]).sum(-1)
    dgam = dgam + bT * Rwk
    dG = dA * bT[..., :, None] * r
    dQK = dP * r
    dqT = gam[..., None] * dQeff + _r._mm(dQK, kT)
    dkT = (bT * gam)[..., None] * dRw + p["ek"][..., None] * dKt + _r._mm(dG + dG.transpose(-1, -2), kT) \
        + _r._mm(dQK.transpose(-1, -2), qT)
    Dr = (dA * bT[..., :, None] * p["G"] + dP * p["QK"]) * r
    e = (dKt * Kt).sum(-1)
    dc = Dr.sum(-1) - Dr.sum(-2) + dgam * gam - e
    dc[..., L - 1] += e.sum(-1) + da * p["a"]
    dlam = -dc.flip(-1).cumsum(-1).flip(-1)                                           # c = -cumsum(lam)
    t = lambda x: x.transpose(2, 3)
    dq, dk_, dv_ = t(dqT), t(dkT), t(dvT)
    if eps is not None:                                                               # back through the normalize / cast
        dq, dk_, dv_ = _norm_bwd(qr, q, dq, eps), _norm_bwd(kr, k, dk_, eps), dv_.to(vr.dtype)
    return dq, dk_, dv_, t(dlam), t(dbeta)


_compiled = {}
_PARTS = {"fwd_a": _fwd_a, "fwd_b": _fwd_b, "bwd_a": _bwd_a, "bwd_b": _bwd_b}


def _impl(name, cuda):
    """One of the four pieces, through torch.compile when retention.CHUNK_COMPILE (BUDGIE_BRANCH_COMPILE=1) on a GPU.
    The state scans run between them, outside the compiled graphs."""
    fn = _PARTS[name]
    if not (_r.CHUNK_COMPILE and cuda):
        return fn
    if name not in _compiled:
        _compiled[name] = torch.compile(fn, dynamic=False)
    return _compiled[name]


class GatedDeltaChunks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, dp, lam, beta, S, eps=None):
        """q, k [B, n, L, H, dk], v [B, n, L, H, dv], dp [B, n, L], lam, beta [B, n, L, H], S [B, H, dk, dv].
        eps None: q, k, v are the normalized fp32 inputs. eps given: they are the raw projections (e.g. fp16), which
        are normalized inside (F.normalize(x.float(), eps=eps); v.float()) and are what is saved for backward (fp16
        instead of fp32 copies + the normalize's own saved tensors: ~335 -> ~100 MB per stage-4 branch call).
        Returns (o [B, n*L, H, dv], S after the last chunk)."""
        cu = q.is_cuda
        O_intra, Q_eff, M, N, X, Tinv = _impl("fwd_a", cu)(q, k, v, dp, lam, beta, eps)
        prev, S = _scan(M, N, S.contiguous(), reverse=False)
        O = _impl("fwd_b", cu)(O_intra, Q_eff, prev)
        ctx.has_inv, ctx.eps = Tinv is not None, eps
        ctx.save_for_backward(q, k, v, dp, lam, beta, X, prev, *((Tinv,) if Tinv is not None else ()))
        return O, S

    @staticmethod
    def backward(ctx, dO, dS):
        q, k, v, dp, lam, beta, X, prev, *rest = ctx.saved_tensors
        Tinv = rest[0] if ctx.has_inv else None
        dS = torch.zeros_like(prev[:, 0]) if dS is None else dS.to(prev.dtype).contiguous()
        cu = q.is_cuda
        dO = dO.contiguous()
        M, QdO = _impl("bwd_a", cu)(q, k, v, dp, lam, beta, X, dO, ctx.eps)
        dSn, dS0 = _scan(M, QdO, dS, reverse=True)                                    # dS_{c-1} = M_c^T dS_c + Q_eff_c^T dO_c
        del M, QdO
        dq, dk, dv, dlam, dbeta = _impl("bwd_b", cu)(q, k, v, dp, lam, beta, X, Tinv, prev, dSn, dO, ctx.eps)
        return dq, dk, dv, None, dlam, dbeta, dS0, None


def run_chunks(q, k, v, dp, lam, beta, S):
    """Drop-in for retention._gated_delta_run_chunks."""
    return GatedDeltaChunks.apply(q, k, v, dp, lam, beta, S, None)


def gated_delta_chunked_raw(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64, eps=1e-6):
    """retention.gated_delta_chunked on the RAW projections q, k, v [B, T, H, d] (any dtype): the L2 normalize of q, k
    and the fp32 cast of v happen inside GatedDeltaChunks (eps), so only the raw tensors are kept for backward.
    lam, beta [B, T, H] and the state are fp32. Same chunk layout (full chunks, then the remainder as one chunk)."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    dt = torch.promote_types(q.dtype, torch.float32)                                   # fp32 (fp64 in tests)
    lam, beta = lam.to(dt), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            args = (q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                    v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                    lam[:, lo:hi].reshape(B, n, L, H), beta[:, lo:hi].reshape(B, n, L, H))
            if FUSED and _fused_ok(*args):
                o, S = _fused().FusedChunks.apply(*args, S, eps)
            else:
                o, S = GatedDeltaChunks.apply(*args, S, eps)
            outs.append(o)
    return torch.cat(outs, 1), S
