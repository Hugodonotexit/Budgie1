"""KDA chunks with a hand-written backward (2026-12-05, the KDA counterpart of gated_delta_manual.py).

Same math, arguments and results as retention.kda_chunked (see retention._kda_chunk_terms), as one autograd.Function
that keeps only the raw q, k, v (fp16 in training), lam, beta, doc_pos, X = [Uv | W] and the states entering each chunk;
the backward recomputes the S-independent chunk terms. The state scans are gated_delta_manual's (Triton with
BUDGIE_BRANCH_SCAN=triton): the KDA scan S' = M S + N has the same form, only M = Diag(a) - Kt^T W is no longer a
multiple of I plus a low-rank term (it was a full matrix there already).

Per chunk and head (row i, column j, channel c, L tokens; S = state entering the chunk; m = the middle row L // 2):
    g_ic = -sum_{t<=i} lam_tc            eu = e^{g - g_m}, ed = e^{g_m - g}  (per element; factors <= e^80, fp32)
    Qu = q o eu, Ku = k o eu, Kd = k o ed   KK = Ku Kd^T, QK = Qu Kd^T  (= sum_c x_ic k_jc e^{g_ic - g_jc}, fp32)
    A = tril_{-1}(E o beta_i KK), P = E o QK    (E: j <= i, same document)        gam = cont o e^g
    X = [Uv | W] = (I + A)^{-1} [beta v | beta gam o k]
    O = P Uv + Q_eff S, Q_eff = gam o q - P W;   S' = M S + N, M = Diag(a) - Kt^T W, N = Kt^T Uv
    Kt_j = inl_j e^{g_L - g_j} o k_j,  a = cont_L e^{g_L}
Backward (after the reverse scan as in gated_delta_manual: dQ_eff = dO S^T, dM = dS' S^T, dN = dS'):
    dP, dUv, dW, dKt, dR, dA as there;  dgam = dQ_eff o q + beta dRw o k  (per element, not summed over c);  da = diag(dM)
    dKK = E o beta_i dA, dQK = E o dP;   dQu = dQK Kd, dKu = dKK Kd, dKd = dKK^T Ku + dQK^T Qu
    dg = dQu o Qu + dKu o Ku - dKd o Kd (row m minus its column sum) + dgam o gam - dKt o Kt (+ sums into row L)
    dlam = -reverse cumsum of dg over the chunk."""
import math

import torch
import torch.nn.functional as F

from . import gated_delta_manual as G
from . import retention as _r


def _prep(q, k, v, dp, lam, beta):
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = ((lag >= 0) & (lag < dp[..., :, None]))[:, :, None]                       # [B, n, 1, L, L]
    below = same & (lag > 0)
    g = (-lam).cumsum(2).transpose(2, 3)                                              # [B, n, H, L, dk]
    m = L // 2
    gm = g[..., m:m + 1, :]
    eu, ed = (g - gm).exp(), (gm - g).exp()
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)
    bT = beta.transpose(2, 3)                                                         # [B, n, H, L]
    Qu, Ku, Kd = qT * eu, kT * eu, kT * ed
    KdT = Kd.transpose(-1, -2)
    KK, QK = Ku @ KdT, Qu @ KdT                                                       # fp32 (dt): factors up to e^80
    zero = torch.zeros((), device=dev, dtype=dt)
    A = torch.where(below, bT[..., :, None] * KK, zero)
    P = torch.where(same, QK, zero)
    cont = (dp > (i + 1))[:, :, None, :, None]                                        # [B, n, 1, L, 1]
    gam = g.exp() * cont
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None, :, None]
    ek = (g[..., L - 1:, :] - g).exp() * in_last                                      # [B, n, H, L, dk]
    a = g[..., L - 1, :].exp() * cont[..., L - 1, :]                                  # [B, n, H, dk]
    eye = torch.eye(L, device=dev, dtype=dt)
    return dict(m=m, same=same, below=below, eu=eu, ed=ed, qT=qT, kT=kT, vT=vT, bT=bT, Qu=Qu, Ku=Ku, Kd=Kd, KK=KK,
                A=A, P=P, gam=gam, ek=ek, a=a, eye=eye)


def _forward_terms(p, dv):
    rhs = torch.cat([p["bT"][..., None] * p["vT"], p["bT"][..., None] * p["gam"] * p["kT"]], -1)
    if G.INVERSE:
        Tinv = torch.linalg.solve_triangular(p["A"] + p["eye"], p["eye"].expand_as(p["A"]), upper=False, unitriangular=True)
        X = Tinv @ rhs
    else:
        Tinv = None
        X = torch.linalg.solve_triangular(p["A"] + p["eye"], rhs, upper=False, unitriangular=True)
    Uv, W = X.split([dv, X.shape[-1] - dv], -1)
    return X, Uv, W, Tinv


def _M_Qeff(p, Uv, W):
    Kt = p["ek"] * p["kT"]
    M = torch.diag_embed(p["a"]) - _r._mm(Kt.transpose(-1, -2), W)
    Q_eff = p["gam"] * p["qT"] - _r._mm(p["P"], W)
    return Kt, M, Q_eff


def _fwd_a(q, k, v, dp, lam, beta, eps=None):
    q, k, v = G._norm(q, k, v, eps)
    p = _prep(q, k, v, dp, lam, beta)
    X, Uv, W, Tinv = _forward_terms(p, v.shape[-1])
    Kt, M, Q_eff = _M_Qeff(p, Uv, W)
    N = _r._mm(Kt.transpose(-1, -2), Uv)
    O_intra = _r._mm(p["P"], Uv)
    return O_intra, Q_eff, M.contiguous(), N.contiguous(), X, Tinv


def _bwd_a(q, k, v, dp, lam, beta, X, dO, eps=None):
    q, k, v = G._norm(q, k, v, eps)
    B, n, L, H, dk = q.shape
    dv = v.shape[-1]
    p = _prep(q, k, v, dp, lam, beta)
    Uv, W = X.split([dv, dk], -1)
    Kt, M, Q_eff = _M_Qeff(p, Uv, W)
    dO = dO.reshape(B, n, L, H, dv).transpose(2, 3)
    QdO = _r._mm(Q_eff.transpose(-1, -2), dO)
    return M.contiguous(), QdO.contiguous()


def _bwd_b(q, k, v, dp, lam, beta, X, Tinv, prev, dSn, dO, eps=None):
    qr, kr, vr = q, k, v
    q, k, v = G._norm(q, k, v, eps)
    B, n, L, H, dk = q.shape
    dv = v.shape[-1]
    p = _prep(q, k, v, dp, lam, beta)
    Uv, W = X.split([dv, dk], -1)
    bT, gam, kT, qT, vT, m = p["bT"], p["gam"], p["kT"], p["qT"], p["vT"], p["m"]
    Kt = p["ek"] * kT
    dO = dO.reshape(B, n, L, H, dv).transpose(2, 3)
    dQeff = _r._mm(dO, prev.transpose(-1, -2))                                        # [B, n, H, L, dk]
    dM = dSn @ prev.transpose(-1, -2)
    PT = p["P"].transpose(-1, -2)
    dP = _r._mm(dO, Uv.transpose(-1, -2)) - _r._mm(dQeff, W.transpose(-1, -2))
    dUv = _r._mm(PT, dO) + _r._mm(Kt, dSn)
    dW = -_r._mm(PT, dQeff) - _r._mm(Kt, dM)
    dKt = _r._mm(Uv, dSn.transpose(-1, -2)) - _r._mm(W, dM.transpose(-1, -2))
    da = dM.diagonal(dim1=-2, dim2=-1)                                                # [B, n, H, dk]
    dX = torch.cat([dUv, dW], -1)
    if Tinv is not None:
        dR = Tinv.transpose(-1, -2) @ dX
    else:
        dR = torch.linalg.solve_triangular((p["A"] + p["eye"]).transpose(-1, -2), dX, upper=True, unitriangular=True)
    zero = torch.zeros((), device=q.device, dtype=q.dtype)
    dA = torch.where(p["below"], -(dR @ X.transpose(-1, -2)), zero)
    dRv, dRw = dR.split([dv, dk], -1)
    dvT = bT[..., None] * dRv
    dbeta = (dRv * vT).sum(-1) + (dRw * gam * kT).sum(-1) + (dA * p["KK"]).sum(-1)
    dgam = dQeff * qT + bT[..., None] * dRw * kT
    dqT = gam * dQeff
    dkT = bT[..., None] * gam * dRw + p["ek"] * dKt
    dKK = dA * bT[..., :, None]
    dQK = torch.where(p["same"], dP, zero)
    Qu, Ku, Kd = p["Qu"], p["Ku"], p["Kd"]
    dQu, dKu = dQK @ Kd, dKK @ Kd                                                     # fp32, as the forward's products
    dKd = dKK.transpose(-1, -2) @ Ku + dQK.transpose(-1, -2) @ Qu
    dqT = dqT + dQu * p["eu"]
    dkT = dkT + dKu * p["eu"] + dKd * p["ed"]
    dg = dQu * Qu + dKu * Ku - dKd * Kd
    dg[..., m, :] -= dg.sum(-2)                                                       # g_m inside eu / ed
    dg = dg + dgam * gam
    e = dKt * Kt
    dg = dg - e
    dg[..., L - 1, :] += e.sum(-2) + da * p["a"]
    dlam = -dg.flip(-2).cumsum(-2).flip(-2)                                           # g = -cumsum(lam)
    t = lambda x: x.transpose(2, 3)
    dq, dk_, dv_ = t(dqT), t(dkT), t(dvT)
    if eps is not None:
        dq, dk_, dv_ = G._norm_bwd(qr, q, dq, eps), G._norm_bwd(kr, k, dk_, eps), dv_.to(vr.dtype)
    return dq, dk_, dv_, t(dlam), t(dbeta)


_fused_mod = None
PATHS = {}    # which path each call took (counted when traced under torch.compile): test_branch.py REQUIRE_FUSED


def _fused():
    """gdn_v100/kda/fused/fused.py (FusedKDAChunks, build/kda_fused.so), loaded by path: next to the live package
    (hsa-transformers/budgie -> gdn_v100/kda/fused), to the development copy (gdn_v100/kda/budgie -> ../fused), else
    the repo's own fused/kda."""
    global _fused_mod
    if _fused_mod is None:
        import importlib.util
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        for path in (os.path.join(here, "..", "gdn_v100", "kda", "fused", "fused.py"), os.path.join(here, "..", "fused", "fused.py"),
                     os.path.join(here, "fused", "kda", "fused.py")):     # last: the repo's own copy (fused/kda)
            if os.path.exists(path):
                break
        spec = importlib.util.spec_from_file_location("budgie_kda_fused", path)
        _fused_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_fused_mod)
        _fused_mod.load()
    return _fused_mod


_compiled = {}
_PARTS = {"fwd_a": _fwd_a, "bwd_a": _bwd_a, "bwd_b": _bwd_b}


def _impl(name, cuda):
    if name == "fwd_b":
        return G._impl("fwd_b", cuda)
    fn = _PARTS[name]
    if not (_r.CHUNK_COMPILE and cuda):
        return fn
    if name not in _compiled:
        _compiled[name] = torch.compile(fn, dynamic=False)
    return _compiled[name]


class KDAChunks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, dp, lam, beta, S, eps=None):
        """q, k [B, n, L, H, dk], v [B, n, L, H, dv], dp [B, n, L], lam [B, n, L, H, dk], beta [B, n, L, H],
        S [B, H, dk, dv]; eps as GatedDeltaChunks (None: normalized fp32 inputs; else raw projections).
        Returns (o [B, n*L, H, dv], S after the last chunk)."""
        cu = q.is_cuda
        O_intra, Q_eff, M, N, X, Tinv = _impl("fwd_a", cu)(q, k, v, dp, lam, beta, eps)
        prev, S = G._scan(M, N, S.contiguous(), reverse=False)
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
        dSn, dS0 = G._scan(M, QdO, dS, reverse=True)
        del M, QdO
        dq, dk, dv, dlam, dbeta = _impl("bwd_b", cu)(q, k, v, dp, lam, beta, X, Tinv, prev, dSn, dO, ctx.eps)
        return dq, dk, dv, None, dlam, dbeta, dS0, None


class KDAGate:
    """KDA's decay before the elementwise math, for the fused gate kernel (fused.FusedKDAGate): per (token, head,
    channel) lam = lam_h softplus(xh + aup) / ln 2. xh [B, T, H] fp32 (a_proj(u) + dt_bias), aup [B, T, H, dk] (a_up's
    output, its dtype), lam_h [H] fp32. full() is the same lam through torch, for the other paths."""

    def __init__(self, xh, aup, lam_h):
        self.xh, self.aup, self.lam_h = xh, aup, lam_h

    def full(self):
        return self.lam_h[:, None] * F.softplus(self.xh[..., None] + self.aup.float()) / math.log(2)

    def __getitem__(self, idx):                     # the [:, lo:hi] slices of a chunk run
        return KDAGate(self.xh[idx], self.aup[idx], self.lam_h)


def kda_chunked_manual(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64, eps=None):
    """retention.kda_chunked through KDAChunks. eps None: q, k, v normalized (fp32 / fp64); eps given: the RAW
    projections (any dtype), normalized inside so only they are kept for backward. lam [B, T, H, dk] is capped at
    retention.KDA_LAM_MAX here (outside the Function: the cap's gradient is autograd's)."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    dt = torch.promote_types(q.dtype, torch.float32)
    if isinstance(lam, KDAGate):
        if G.FUSED and eps is not None and chunk == 128 and T % chunk == 0 and _fused().gate_ok(lam.xh, lam.aup, lam.lam_h):
            n = T // chunk
            args = (q.reshape(B, n, chunk, H, dk), k.reshape(B, n, chunk, H, dk), v.reshape(B, n, chunk, H, dv),
                    doc_pos.reshape(B, n, chunk))
            b5 = beta.to(dt).reshape(B, n, chunk, H)
            if _fused().ok(*args, None, b5) and lam.xh.is_contiguous():
                S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
                PATHS['fused_gate'] = PATHS.get('fused_gate', 0) + 1
                return _fused().FusedKDAGate.apply(*args, lam.xh, lam.aup, lam.lam_h, b5, S, eps, _r.KDA_LAM_MAX)
        lam = lam.full()
    lam, beta = lam.to(dt).clamp(max=_r.KDA_LAM_MAX), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            args = (q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                    v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                    lam[:, lo:hi].reshape(B, n, L, H, dk), beta[:, lo:hi].reshape(B, n, L, H))
            if G.FUSED and eps is not None and _fused().ok(*args):    # BUDGIE_BRANCH_FUSED: full chunks of fp16 heads
                PATHS['fused'] = PATHS.get('fused', 0) + 1
                o, S = _fused().FusedKDAChunks.apply(*args, S, eps)
            else:
                PATHS['manual'] = PATHS.get('manual', 0) + 1
                o, S = KDAChunks.apply(*args, S, eps)
            outs.append(o)
    return torch.cat(outs, 1), S
