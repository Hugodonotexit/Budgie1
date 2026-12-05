"""A linear-attention branch that runs in parallel with a block's local layers and writes one gated residual
term just before the block's global layer. Two state updates (config.lin_rule):

"gated_delta" (default for new models): Gated DeltaNet, see gated_delta_reference below; per-token decay and
write strength, and the delta rule replaces the value stored at a key instead of adding to it.

"kda" (Kimi Delta Attention): Gated DeltaNet with the decay per key channel instead of per head, see
kda_reference below; the state's rows (keys) forget at their own rates.

"retention" (configs written before lin_rule): fixed-decay RetNet-style retention.
Per head, with decay lambda = ln2 / half_life and gamma = exp(-lambda) (fixed, not learned):

    S_t = gamma * S_{t-1} + (1 - gamma) * k_t v_t^T           fp32, zeroed at a document start
    o_t = q_t^T S_t / (1 - gamma^{n_t})                       n_t = tokens since the document start, t included

Dividing by (1 - gamma^n) turns S into a weighted average, so its scale stays bounded at any position
(unnormalized it would reach about 1e5 * |v| at a 64k half-life, past fp16's range). q and k are L2-
normalized. `retention_reference` is the token-by-token fp64 oracle; `retention_chunked` computes the same
thing `chunk` tokens at a time with every exponent <= 0.
"""

import functools
import math
import os
import weakref

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from transformers.cache_utils import Cache
from transformers.modeling_layers import GradientCheckpointingLayer

from . import kernels
if False:   # never runs: transformers copies only `from .x import` modules next to a saved checkpoint (save_pretrained)
    from .gated_delta_manual import __doc__ as _gated_delta_manual_doc  # noqa: F401
    from .kda_manual import __doc__ as _kda_manual_doc  # noqa: F401
from .cache import BRANCH_CONV
from .configuration_budgie import BudgieConfig
from .convolution import CausalConv
from .norms import RMSNorm
from .offload import offload_checkpoint


def document_positions(is_bos, prev=None, valid=None):
    """1-based position of every token within its document: [B, T] int64.

    Counted from the last document start (`is_bos`) at or before the token, or from the start of the
    sequence if there has been none; `prev` [B] is the position of the last token of an earlier call
    (a cache), so a document continues across calls. Padding (`valid` False) is not counted and gets 0.
    Tokens j <= i are in the same document exactly when i - j < doc_pos[i]. With no ids at all
    (`inputs_embeds`), pass an all-False `is_bos`: the sequence is then one document."""
    valid = torch.ones_like(is_bos) if valid is None else valid.bool()
    count = valid.long().cumsum(1)  # real tokens so far in this call, 1-based
    last_start = torch.cummax(torch.where(is_bos & valid, count, torch.zeros_like(count)), dim=1).values
    prev = torch.zeros(is_bos.shape[0], dtype=torch.long, device=is_bos.device) if prev is None else prev.long()
    pos = torch.where(last_start > 0, count - last_start + 1, prev[:, None] + count)
    return torch.where(valid, pos, torch.zeros_like(pos))


def retention_reference(q, k, v, lam, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam: [H]; doc_pos: [B, T].
    Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam = (t.double() for t in (q, k, v, lam))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    gamma, one_minus_gamma = torch.exp(-lam), -torch.expm1(-lam)
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = gamma[None, :, None, None] * S + one_minus_gamma[None, :, None, None] * k[:, t, :, :, None] * v[:, t, :, None, :]
        n = doc_pos[:, t].double().clamp_min(1)[:, None]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S) / (-torch.expm1(-lam[None, :] * n))[..., None])
    return torch.stack(out, 1), S


def _chunk_terms(q, k, v, dp, lam):
    """Everything about a batch of chunks that does not depend on the state carried into it. Shapes
    [B, n, L, H, d] for q, k, v and [B, n, L] for dp (n chunks of L tokens). Returns
        O_intra  [B, n, L, H, dv]  the within-chunk part of the output, not yet divided by 1 - gamma^n
        cross_w  [B, n, L, H]      weight of q_i^T S_prev: e^{-lam (i+1)}, or 0 for tokens outside the carried document
        denom    [B, n, L, H]      1 - gamma^{n_i}
        U        [B, n, H, dk, dv] what the chunk adds to the state
        a        [B, n, H]         factor the incoming state is multiplied by (0 if the chunk ends in a new document)."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    one_minus_gamma = -torch.expm1(-lam)  # 1 - gamma, without cancellation
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    allowed = (lag >= 0) & (lag < dp[..., :, None])                                       # j <= i and the same document, [B, n, L, L]
    decay = torch.exp(-lam[:, None, None] * lag.clamp_min(0).to(dt))                      # [H, L, L]
    A = torch.einsum("bnihd,bnjhd->bnhij", q, k) * (decay * one_minus_gamma[:, None, None])[None, None] * allowed[:, :, None]
    O_intra = torch.einsum("bnhij,bnjhv->bnihv", A, v)
    cont = dp > (i + 1)                                                                   # in the document that spans into this chunk
    cross_w = torch.exp(-lam * (i + 1).to(dt)[:, None]) * cont[..., None]
    denom = -torch.expm1(-lam * dp.to(dt).clamp_min(1)[..., None])
    weight = one_minus_gamma * torch.exp(-lam * (L - 1 - i).to(dt)[:, None])              # [L, H]
    in_last_doc = (L - 1 - i) < dp[..., L - 1:L]                                          # [B, n, L]
    U = torch.einsum("bnjhd,bnjhv->bnhdv", k * (weight * in_last_doc[..., None])[..., None], v)
    a = torch.exp(-lam * L) * cont[:, :, L - 1, None]
    return O_intra, cross_w, denom, U, a


def _run_chunks(q, k, v, dp, lam, S):
    """Chunk terms for all n chunks at once, then the only sequential part: S_c = a_c S_{c-1} + U_c,
    one fused op per chunk. Returns (o [B, n*L, H, dv], S after the last chunk)."""
    O_intra, cross_w, denom, U, a = _chunk_terms(q, k, v, dp, lam)
    n = U.shape[1]
    a = a[..., None, None]
    prev = []
    for c in range(n):
        prev.append(S)
        S = torch.addcmul(U[:, c], a[:, c], S)
    prev = torch.stack(prev, 1)                                                           # state entering each chunk, [B, n, H, dk, dv]
    O = (O_intra + cross_w[..., None] * torch.einsum("bnihd,bnhdv->bnihv", q, prev)) / denom[..., None]
    return O.flatten(1, 2), S


def retention_chunked(q, k, v, lam, doc_pos, S_init=None, chunk=64):
    """The same recurrence, `chunk` tokens at a time; same arguments and results as retention_reference.

    Within a chunk (i, j = 0 .. L-1, every exponent <= 0):
        cross:  O_i  = e^{-lam (i+1)} q_i^T S_prev            only for tokens in the previous chunk's last document
        intra:  O_i += sum_{j<=i, same doc} (1-gamma) e^{-lam (i-j)} (q_i . k_j) v_j
        state:  S    = e^{-lam L} S_prev + sum_{j in the chunk's last doc} (1-gamma) e^{-lam (L-1-j)} k_j v_j^T
    S_prev is kept only if the chunk's last token is in that same document. Only the S recurrence runs
    chunk after chunk; every other term is computed for all chunks at once. The `T % chunk` tokens left
    over form one shorter chunk of their own -- never padded, so nothing spurious enters a carried state."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam = lam.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            o, S = _run_chunks(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk), v[:, lo:hi].reshape(B, n, L, H, dv),
                               doc_pos[:, lo:hi].reshape(B, n, L), lam, S)
            outs.append(o)
    return torch.cat(outs, 1), S


# ---------------------------------------------------------------------------
# Gated DeltaNet (lin_rule = "gated_delta")
# ---------------------------------------------------------------------------
#
# Per head, with a per-token decay alpha_t = exp(-lam_t) and write strength beta_t in (0, 1):
#
#     S_t = alpha_t S_{t-1} + beta_t k_t (v_t - alpha_t S_{t-1}^T k_t)^T  =  alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
#     o_t = q_t^T S_t
#
# S [dk, dv] maps a key to a value. Writing v_t at k_t first removes what S already returns for k_t (the delta
# rule), so a new value replaces the old one at that key instead of adding to it. With |k| = 1 and beta <= 1 every
# step is a contraction plus a bounded write, so S stays bounded with no normalization.


def gated_delta_reference(q, k, v, lam, beta, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam, beta: [B, T, H]; doc_pos: [B, T].
    Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam, beta = (t.double() for t in (q, k, v, lam, beta))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = torch.exp(-lam[:, t])[..., None, None] * S
        kt = k[:, t]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)                             # what to write minus what is there
        S = S + beta[:, t][..., None, None] * kt[..., :, None] * err[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


# The chunked Gated DeltaNet's matmuls in a lower precision (2026-11-29, for the V100: fla's kernel is slow on sm_70, so
# the branch runs this PyTorch path, whose fp32 matmuls miss the tensor cores). BUDGIE_BRANCH_MM=fp16: the six chunk
# products and Q_eff @ S_prev take fp16 operands (fp32 accumulation in cuBLAS, result back to fp32); the decays, masks,
# the triangular solve and the state recurrence S = M S + N stay fp32. That is about the precision fla gets on the PC,
# where Triton runs these fp32 dots as TF32 (10-bit mantissa, as fp16). Unset: everything in the input dtype, as before.
# BUDGIE_BRANCH_COMPILE=1: the chunk terms (element-wise work on [.., L, L] tensors) through torch.compile.
CHUNK_MM_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("BUDGIE_BRANCH_MM", ""))
CHUNK_COMPILE = os.environ.get("BUDGIE_BRANCH_COMPILE", "0") == "1"
# BUDGIE_BRANCH_MANUAL=1 (2026-12-04, gdn_v100 project): the chunks as one autograd.Function with a hand-written
# backward (gated_delta_manual.py; gradcheck + fp64 reference exact). Off by default.
CHUNK_MANUAL = os.environ.get("BUDGIE_BRANCH_MANUAL", "0") == "1"


def _mm(a, b):
    """a @ b, in CHUNK_MM_DTYPE when set (and the inputs are on a GPU), returned in a's dtype."""
    if CHUNK_MM_DTYPE is None or not a.is_cuda:
        return a @ b
    return (a.to(CHUNK_MM_DTYPE) @ b.to(CHUNK_MM_DTYPE)).to(a.dtype)


def _gated_delta_chunk_terms(q, k, v, dp, lam, beta):
    """Everything about a batch of chunks that does not depend on the state carried into it. q, k [B, n, L, H, dk],
    v [B, n, L, H, dv], dp [B, n, L], lam and beta [B, n, L, H]. With c_i the within-chunk cumulative log decay
    (Gamma_i = e^{c_i}) and r_ij = e^{c_i - c_j} for j <= i in the same document (0 otherwise), the per-token write
    u_i = beta_i (v_i - Gamma_i k_i^T S_prev - sum_{j<i} r_ij (k_j . k_i) u_j) is a unit lower-triangular system
    (I + A) U = beta V - beta Gamma K S_prev. Splitting it into U = Uv - W S_prev gives, all independent of S_prev:
        O_intra [B, n, H, L, dv]    P Uv, with P_ij = r_ij (q_i . k_j)
        Q_eff   [B, n, H, L, dk]    Gamma q - P W:  o = O_intra + Q_eff S_prev
        M       [B, n, H, dk, dk]   Gamma_L I - K~^T W  and
        N       [B, n, H, dk, dv]   K~^T Uv:  S_next = M S_prev + N, with K~_j = (Gamma_L / Gamma_j) k_j
    Every exponent is <= 0. Gamma (on S_prev) is 0 for tokens outside the document carried into the chunk, and K~
    covers only the chunk's last document, so a document start cuts the chain exactly as in the reference."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = (lag >= 0) & (lag < dp[..., :, None])                                         # j <= i and the same document, [B, n, L, L]
    c = (-lam).cumsum(2).transpose(2, 3)                                                  # [B, n, H, L]
    r = (c[..., :, None] - c[..., None, :]).masked_fill(~same[:, :, None], float("-inf")).exp()   # [B, n, H, L, L]
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)                  # [B, n, H, L, d]
    bT = beta.transpose(2, 3)                                                             # [B, n, H, L]
    A = (bT[..., :, None] * r * _mm(kT, kT.transpose(-1, -2))).tril(-1)                  # strictly below the diagonal
    P = r * _mm(qT, kT.transpose(-1, -2))
    cont = (dp > (i + 1))[:, :, None]                                                     # [B, n, 1, L]: in the carried document
    gam = c.exp() * cont                                                                  # [B, n, H, L]
    eye = torch.eye(L, device=dev, dtype=dt)
    rhs = torch.cat([bT[..., None] * vT, (bT * gam)[..., None] * kT], -1)
    X = torch.linalg.solve_triangular(A + eye, rhs, upper=False, unitriangular=True)
    Uv, W = X.split([vT.shape[-1], kT.shape[-1]], -1)
    O_intra = _mm(P, Uv)
    Q_eff = gam[..., None] * qT - _mm(P, W)
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None]                                # [B, n, 1, L]: in the chunk's last document
    Kt = ((c[..., L - 1:] - c).exp() * in_last)[..., None] * kT                           # [B, n, H, L, dk]
    a = (c[..., L - 1].exp() * cont[..., L - 1])[..., None, None]                         # [B, n, H, 1, 1]
    M = a * torch.eye(kT.shape[-1], device=dev, dtype=dt) - _mm(Kt.transpose(-1, -2), W)
    N = _mm(Kt.transpose(-1, -2), Uv)
    return O_intra, Q_eff, M, N


@functools.cache
def _compiled_chunk_terms():
    return torch.compile(_gated_delta_chunk_terms, dynamic=False)


def _gated_delta_run_chunks(q, k, v, dp, lam, beta, S):
    """Chunk terms for all n chunks at once, then the only sequential part, S_c = M_c S_{c-1} + N_c.
    Returns (o [B, n*L, H, dv], S after the last chunk)."""
    if CHUNK_MANUAL:
        from . import gated_delta_manual
        return gated_delta_manual.run_chunks(q, k, v, dp, lam, beta, S)
    terms = _compiled_chunk_terms() if CHUNK_COMPILE and q.is_cuda else _gated_delta_chunk_terms
    return _scan_terms(*terms(q, k, v, dp, lam, beta), S)


def _scan_terms(O_intra, Q_eff, M, N, S):
    """The only sequential part, S_c = M_c S_{c-1} + N_c, then the outputs. Returns (o [B, n*L, H, dv], last S)."""
    prev = []
    # unbind, not M[:, c] / N[:, c] (2026-12-04): each indexing's backward is a full-size zero tensor with one slice filled,
    # summed over the chunks (fp32 fill + add ~20 of 54 ms of a stage-4 branch fwd+bwd on the V100); unbind's backward is
    # one stack. Same values and gradients.
    for Mc, Nc in zip(M.unbind(1), N.unbind(1)):
        prev.append(S)
        S = torch.baddbmm(Nc.flatten(0, 1), Mc.flatten(0, 1), S.flatten(0, 1)).view_as(S)
    prev = torch.stack(prev, 1)                                                           # state entering each chunk, [B, n, H, dk, dv]
    O = O_intra + _mm(Q_eff, prev)                                                        # [B, n, H, L, dv]
    return O.transpose(2, 3).flatten(1, 2), S


def gated_delta_chunked(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64):
    """The Gated DeltaNet recurrence `chunk` tokens at a time; same arguments and results as gated_delta_reference.
    Within a chunk it solves one L x L unit-triangular system per head (the WY form of the delta rule), so the
    cost and memory per chunk grow with chunk^2. As in retention_chunked, the `T % chunk` tokens left over form
    one shorter chunk of their own."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam, beta = lam.to(dt), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            o, S = _gated_delta_run_chunks(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                                           v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                                           lam[:, lo:hi].reshape(B, n, L, H), beta[:, lo:hi].reshape(B, n, L, H), S)
            outs.append(o)
    return torch.cat(outs, 1), S


# ---------------------------------------------------------------------------
# Kimi Delta Attention (lin_rule = "kda", 2026-12-05)
# ---------------------------------------------------------------------------
#
# Gated DeltaNet with a diagonal decay: per token, head AND key channel, alpha_t = exp(-lam_t), lam_t [dk]:
#
#     S_t = Diag(alpha_t) S_{t-1} + beta_t k_t (v_t - k_t^T Diag(alpha_t) S_{t-1})^T,    o_t = q_t^T S_t
#
# Row c of S (key channel c) forgets at its own rate. With every channel of a head at the same lam this is exactly
# gated_delta_reference. The chunked form is _gated_delta_chunk_terms' with the scalar decays turned into diagonals;
# the one new piece is the pairwise decay e^{g_i - g_j} (g = within-chunk cumulative log decay, per channel) inside
# q_i . k_j and k_i . k_j, which no longer factors out of the dot product. It is folded into the operands instead,
# relative to the chunk's middle token m: (q_i e^{g_i - g_m}) . (k_j e^{g_m - g_j}). Each factor can exceed 1 but
# their product is the true decay (<= 1 for j <= i); with lam capped at KDA_LAM_MAX per token, no factor passes
# e^{KDA_LAM_MAX * chunk / 2} = e^80 at chunk 128, inside fp32 (e^88), so those two products run in fp32 (at least);
# entries with j > i are masked. Measured on the stage-4 Gated DeltaNet at step 13,250 (gdn_v100/kda/probe_lam.py, 6
# held-out windows): per-token lam up to 0.30 (p99.99 0.27, block 0), at most 13.2 summed over 64 tokens, i.e. factors
# up to e^13 (fp16 would overflow) and a cap 4x above the largest decay seen, so the conversion is exact.
KDA_LAM_MAX = 1.25


def kda_reference(q, k, v, lam, beta, doc_pos, S_init=None):
    """Token-by-token fp64 oracle. q, k: [B, T, H, dk]; v: [B, T, H, dv]; lam: [B, T, H, dk]; beta: [B, T, H];
    doc_pos: [B, T]. Returns (o [B, T, H, dv], S [B, H, dk, dv]). S is zeroed at every token with doc_pos == 1."""
    q, k, v, lam, beta = (t.double() for t in (q, k, v, lam, beta))
    B, T, H, dk = q.shape
    S = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64, device=q.device) if S_init is None else S_init.double().clone()
    out = []
    for t in range(T):
        S = torch.where((doc_pos[:, t] == 1)[:, None, None, None], torch.zeros_like(S), S)
        S = torch.exp(-lam[:, t])[..., None] * S                                         # row c by its own decay
        kt = k[:, t]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + beta[:, t][..., None, None] * kt[..., :, None] * err[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


def _kda_chunk_terms(q, k, v, dp, lam, beta):
    """_gated_delta_chunk_terms with a per-channel decay: q, k [B, n, L, H, dk], v [B, n, L, H, dv], dp [B, n, L],
    lam [B, n, L, H, dk], beta [B, n, L, H]. Same results (O_intra, Q_eff, M, N), with Gamma_i = Diag(e^{g_i}):
        u_i = beta_i (v_i - k_i^T Gamma_i S_prev - sum_{j<i} (k_i^T Gamma_i Gamma_j^-1 k_j) u_j)
        o_i = q_i^T Gamma_i S_prev + sum_{j<=i} (q_i^T Gamma_i Gamma_j^-1 k_j) u_j
        S_next = Gamma_L S_prev + sum_j Gamma_L Gamma_j^-1 k_j u_j^T    (each only within the carried / last document)."""
    L, dev, dt = q.shape[2], q.device, q.dtype
    i = torch.arange(L, device=dev)
    lag = i[:, None] - i[None, :]
    same = ((lag >= 0) & (lag < dp[..., :, None]))[:, :, None]                          # [B, n, 1, L, L]
    g = (-lam).cumsum(2).transpose(2, 3)                                                  # [B, n, H, L, dk], <= 0, falling
    qT, kT, vT = q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3)                  # [B, n, H, L, d]
    bT = beta.transpose(2, 3)                                                             # [B, n, H, L]
    gm = g[..., L // 2:L // 2 + 1, :]                                                     # the middle token's, [B, n, H, 1, dk]
    hi = torch.promote_types(dt, torch.float32)                                           # fp32 at least: factors up to e^80
    up, down = (g - gm).to(hi).exp(), (gm - g).to(hi).exp()
    kj = (kT.to(hi) * down).transpose(-1, -2)                                             # k_j e^{g_m - g_j}, as [.., dk, L]
    zero = torch.zeros((), device=dev, dtype=dt)
    KK = ((kT.to(hi) * up) @ kj).to(dt)                                                   # k_i^T Gamma_i Gamma_j^-1 k_j
    QK = ((qT.to(hi) * up) @ kj).to(dt)
    A = torch.where(same & (lag > 0), bT[..., :, None] * KK, zero)                        # strictly below the diagonal
    P = torch.where(same, QK, zero)
    cont = (dp > (i + 1))[:, :, None, :, None]                                            # [B, n, 1, L, 1]: in the carried document
    gam = g.exp() * cont                                                                  # [B, n, H, L, dk]
    eye = torch.eye(L, device=dev, dtype=dt)
    rhs = torch.cat([bT[..., None] * vT, bT[..., None] * gam * kT], -1)
    X = torch.linalg.solve_triangular(A + eye, rhs, upper=False, unitriangular=True)
    Uv, W = X.split([vT.shape[-1], kT.shape[-1]], -1)
    O_intra = _mm(P, Uv)
    Q_eff = gam * qT - _mm(P, W)
    in_last = ((L - 1 - i) < dp[..., L - 1:L])[:, :, None, :, None]                       # [B, n, 1, L, 1]: in the chunk's last document
    Kt = ((g[..., L - 1:, :] - g).exp() * in_last) * kT                                   # [B, n, H, L, dk]
    a = g[..., L - 1, :].exp() * cont[..., L - 1, :]                                      # [B, n, H, dk]
    M = torch.diag_embed(a) - _mm(Kt.transpose(-1, -2), W)
    N = _mm(Kt.transpose(-1, -2), Uv)
    return O_intra, Q_eff, M, N


@functools.cache
def _compiled_kda_terms():
    return torch.compile(_kda_chunk_terms, dynamic=False)


def kda_chunked(q, k, v, lam, beta, doc_pos, S_init=None, chunk=64):
    """The KDA recurrence `chunk` tokens at a time; same arguments and results as kda_reference (the `T % chunk`
    tokens left over form one shorter chunk). lam is capped at KDA_LAM_MAX per token (see above)."""
    B, T, H, dk = q.shape
    dv, dt = v.shape[-1], q.dtype
    lam, beta = lam.to(dt).clamp(max=KDA_LAM_MAX), beta.to(dt)
    S = torch.zeros(B, H, dk, dv, dtype=dt, device=q.device) if S_init is None else S_init.to(dt)
    terms_fn = _compiled_kda_terms() if CHUNK_COMPILE and q.is_cuda else _kda_chunk_terms
    full = T // chunk * chunk
    outs = []
    for lo, hi, L in ((0, full, chunk), (full, T, T - full)):
        if hi > lo:
            n = (hi - lo) // L
            terms = terms_fn(q[:, lo:hi].reshape(B, n, L, H, dk), k[:, lo:hi].reshape(B, n, L, H, dk),
                             v[:, lo:hi].reshape(B, n, L, H, dv), doc_pos[:, lo:hi].reshape(B, n, L),
                             lam[:, lo:hi].reshape(B, n, L, H, dk), beta[:, lo:hi].reshape(B, n, L, H))
            o, S = _scan_terms(*terms, S)
            outs.append(o)
    return torch.cat(outs, 1), S


def gated_delta_fla(q, k, v, lam, beta, doc_pos, S_init=None, backend=None):
    """gated_delta_chunked through flash-linear-attention's chunk_gated_delta_rule (kernels.py, "gated_delta"): same
    arguments and results up to rounding. No padding (every doc_pos >= 1). The rows are laid end to end and every
    document is one variable-length sequence (cu_seqlens), so a document start resets the state exactly; fla takes
    the decay as a natural log (g = -lam) and is told not to scale q (scale 1). `backend` replaces fla's function
    (tests). One small device-to-host copy per call, for the document starts."""
    backend = backend or kernels.fla_chunk_gated_delta_rule
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    starts = doc_pos == 1
    starts[:, 0] = True                                                                  # every row starts a sequence
    cu_cpu = torch.cat([starts.flatten().cpu().nonzero().squeeze(1), torch.tensor([B * T])])
    cu = cu_cpu.to(q.device, non_blocking=True)
    N = cu_cpu.numel() - 1
    first = torch.searchsorted(cu_cpu[:-1], torch.arange(B) * T)                         # each row's first sequence
    last = torch.cat([first[1:], torch.tensor([N])]) - 1                                 # ... and its last
    h0 = None
    if S_init is not None:                                                               # into each row's first sequence,
        keep = (doc_pos[:, 0] != 1).to(S_init.dtype)[:, None, None, None]                # unless the row starts a document
        h0 = S_init.new_zeros(N, H, dk, dv).index_copy(0, first.to(q.device), S_init * keep)
    flat = lambda t: t.reshape(1, B * T, *t.shape[2:])
    o, S_all = backend(flat(q), flat(k), flat(v), flat(-lam), flat(beta), scale=1.0, initial_state=h0,
                       output_final_state=True, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu)
    # index_select, not S_all[last]: same values and gradients, but advanced indexing's backward is a sorted index_put
    # with accumulation (indexing_backward_kernel, ~0.3 s per call on the V100 at [sequences, 32, 128, 128] fp32);
    # index_select's is a plain index_add (`last` has no repeats)
    return o.reshape(B, T, H, dv), S_all[last.to(q.device)]


# ---------------------------------------------------------------------------
# running the branch on another GPU
# ---------------------------------------------------------------------------

_side_streams = {}


def _side_stream(device):
    if device not in _side_streams:
        _side_streams[device] = torch.cuda.Stream(device)
    return _side_streams[device]


def _hop(x, device, host_wait=False):
    """x copied to `device` through pinned host memory, on side streams of both GPUs.

    Only the destination waits for the source. Tensor.to() between GPUs also makes the SOURCE's stream
    wait for whatever the destination has queued, which would tie the two GPUs' streams together and
    remove the overlap this exists for. The result is ready on the destination's current stream.

    host_wait: block this thread until the copy has left the source before queueing the destination's
    wait. Used by the backward copies from the branch GPU, which run in autograd's worker thread for
    that GPU: without it the wait is queued when the branch's backward has just been queued, early in
    the main GPU's stream, which then stalls there until the branch's backward is done."""
    src_side, dst_side = _side_stream(x.device), _side_stream(device)
    src_side.wait_stream(torch.cuda.current_stream(x.device))
    host = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
    with torch.cuda.stream(src_side):
        host.copy_(x, non_blocking=True)
    x.record_stream(src_side)
    left = src_side.record_event()
    if host_wait:
        left.synchronize()
    dst_side.wait_event(left)
    with torch.cuda.stream(dst_side):
        out = host.to(device, non_blocking=True)
    current = torch.cuda.current_stream(device)
    current.wait_stream(dst_side)
    out.record_stream(current)
    return out


class _ToDevice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, device, host_wait_back):
        ctx.src, ctx.host_wait_back = x.device, host_wait_back
        return _hop(x, device)

    @staticmethod
    def backward(ctx, grad):
        return _hop(grad, ctx.src, ctx.host_wait_back), None, None


# forward_on's weights on the branch GPU, cached for a whole optimizer step (2026-11-29): copied there once per step as
# leaves whose gradients accumulate there over the micro-batches, and added to the parameters' .grad by
# flush_remote_grads() once per step (train.py, before the all-reduce), instead of a differentiable copy of every
# weight there and of its gradient back on every micro-batch. BUDGIE_BRANCH_WEIGHT_CACHE=0: the per-call copies.
BRANCH_WEIGHT_CACHE = os.environ.get("BUDGIE_BRANCH_WEIGHT_CACHE", "1") == "1"
_REMOTE_GEN = [0]
_CACHED_BRANCHES = weakref.WeakSet()


def flush_remote_grads():
    """Adds the cached remote weights' gradients to their parameters' .grad and marks the copies stale (the optimizer
    step is about to change the weights). Once per optimizer step, after the last backward."""
    for branch in list(_CACHED_BRANCHES):
        params = dict(branch.named_parameters())
        for name, (w, _) in branch._remote_weights.items():
            if w.grad is None:
                continue
            p = params[name]
            g = _hop(w.grad, p.device).to(p.dtype)
            if p.grad is None:
                p.grad = g
            else:
                p.grad.add_(g)
            w.grad = None
    _REMOTE_GEN[0] += 1


def to_device(x, device, host_wait_back=False):
    """Differentiable copy of x to another GPU with one-way ordering (see _hop). host_wait_back: its
    gradient's copy back waits on the host (for copies onto the branch GPU; see _hop)."""
    if x.device == device:
        return x
    return _ToDevice.apply(x, device, host_wait_back)


def branch_half_lives(config: BudgieConfig, block: int):
    """The decay half-life (tokens) of each head of `block`'s branch, a list of `lin_heads` floats.

    One grid: head j of H sits at fraction (j + block / num_blocks) / H of the way (in log2) across
    `lin_half_life_range`, so the blocks, staggered, together cover the range more densely.

    A widened branch (`config.lin_stages()` = [B, ..., H], see grow_branch.py): the B heads of the first
    stage stay exactly where the B-head grid put them, because their weights were trained for those decays.
    At each widening from P heads to N, head P + k, with j = k % P and m = 1 + k // P, goes m / N past
    existing head j (wrapping around the range), so the union is one even grid of N points spaced 1/N apart."""
    lo, hi = config.lin_half_life_range
    stages, off = config.lin_stages(), block / config.num_blocks
    base = stages[0]
    log_lo, span = math.log2(lo), math.log2(hi) - math.log2(lo)
    out = [2.0 ** (log_lo + span * (j + off) / base) for j in range(base)]
    frac = [(j + off) / base for j in range(base)]
    for prev, n in zip(stages, stages[1:]):
        for k in range(n - prev):
            j, m = k % prev, 1 + k // prev
            frac.append((frac[j] + m / n) % 1.0)
            out.append(2.0 ** (log_lo + span * frac[-1]))
    return out


@torch.compiler.disable
def _recurrence(q, k, v, lam, beta, doc_pos, S_init, chunk, fla_ok, raw=False):
    """The branch's recurrence, kept out of torch.compile (a compiled branch, train.py COMPILE_BRANCH, becomes two
    graphs around it): fla's kernel reads the document starts back to the host and is its own Triton autograd
    function, and the PyTorch chunked fallbacks run as before. `beta` None: plain retention (lam is lam_h)."""
    if raw:                                                                              # q, k, v not yet normalized
        if isinstance(lam, tuple) or lam.dim() == q.dim():                               # KDA (2026-12-05; gate parts)
            from . import kda_manual
            if isinstance(lam, tuple):
                lam = kda_manual.KDAGate(*lam)
            return kda_manual.kda_chunked_manual(q, k, v, lam, beta, doc_pos, S_init, chunk, 1e-6)
        from . import gated_delta_manual
        return gated_delta_manual.gated_delta_chunked_raw(q, k, v, lam, beta, doc_pos, S_init, chunk, 1e-6)
    if beta is None:
        return retention_chunked(q, k, v, lam, doc_pos, S_init, chunk)
    if lam.dim() == q.dim():                                                             # per channel: KDA (no fla, no fused path)
        return kda_chunked(q, k, v, lam, beta, doc_pos, S_init, chunk)
    if fla_ok and kernels.use("gated_delta", q):
        return gated_delta_fla(q, k, v, lam, beta, doc_pos, S_init)
    return gated_delta_chunked(q, k, v, lam, beta, doc_pos, S_init, chunk)


class RetentionBranch(GradientCheckpointingLayer):
    """The retention branch of one block: y = g * Wo(head_norm(retention(conv(norm(x0))))).

    With `lin_head_gate` each head's normalized output is first multiplied by a per-token sigmoid
    gate, sigmoid(W_h u + b_h), read from the same input u = conv(norm(x0)) as q, k and v: the branch
    can switch a head off where its long memory is no use. Initially W is small and b = 0, so every
    gate is about 0.5 (on top of g).

    Reads x0, the residual stream at the start of the block, through its own RMSNorm and causal conv
    (identity at init). No RoPE: the decay supplies recency. Everything from the L2-norm to the head
    norm is fp32 whatever the model dtype, and the state is always fp32; only the four projections
    run in the model dtype. Returns the residual term in fp32 [B, T, d]."""

    def __init__(self, config: BudgieConfig, block: int, layer_idx: int):
        super().__init__()
        d, H, dk = config.hidden_size, config.lin_heads, config.lin_head_dim
        self.heads, self.head_dim, self.chunk, self.layer_idx, self.eps = H, dk, config.lin_chunk, layer_idx, config.rms_norm_eps
        self.norm = RMSNorm(d, config.rms_norm_eps)
        self.conv = CausalConv(d, config.lin_conv_kernel, layer_idx, BRANCH_CONV)
        self.q_proj = nn.Linear(d, H * dk, bias=False)
        self.k_proj = nn.Linear(d, H * dk, bias=False)
        self.v_proj = nn.Linear(d, H * dk, bias=False)
        self.o_proj = nn.Linear(H * dk, d, bias=False)
        self.head_gate = nn.Linear(d, H) if config.lin_head_gate else None
        # Gated DeltaNet: per token and head, decay lam = lam_h * softplus(a_proj(u) + dt_bias) / ln2 (exactly the
        # head's half-life lam_h while a_proj = 0 and dt_bias = 0, as initialized) and write strength
        # beta = sigmoid(b_proj(u)). The half-life grid stays a fixed float per head, so the learned parameters
        # sit near 0, where fp16 resolves small updates.
        self.rule = config.lin_rule
        if self.rule in ("gated_delta", "kda"):
            self.a_proj = nn.Linear(d, H, bias=False)
            self.b_proj = nn.Linear(d, H)
            self.dt_bias = nn.Parameter(torch.zeros(H))
        if self.rule == "kda":
            # KDA's per-channel decay on top of the per-head one: softplus(a_proj(u) + dt_bias + a_up(a_down(u))) per
            # (head, key channel). a_up (weight and bias) starts at zero, so every channel starts at its head's decay
            # and a converted Gated DeltaNet branch computes exactly what it did (convert_kda.py)
            r = config.lin_gate_rank
            self.a_down = nn.Linear(d, r, bias=False)
            self.a_up = nn.Linear(r, H * dk)
        self.gain = nn.Parameter(torch.ones(H, dk))
        self.g = nn.Parameter(torch.full((d,), config.lin_gate_init))
        # Fixed decay half-lives, log-uniform over lin_half_life_range and staggered by block so the blocks
        # together cover the range more densely. Plain floats, not a buffer: a buffer would be rounded by
        # model.half() and left uninitialized by from_pretrained's meta-device construction.
        self._half_life = branch_half_lives(config, block)
        self._half_life_on = {}  # device -> tensor: building it from the list is a blocking host-to-device copy
        self.stats = None  # set when a caller turns on `record_stats`
        self.record_stats = False
        self._head_mask = None      # see set_head_mask
        self._head_mask_on = {}

    def set_head_mask(self, mask):
        """Multiply every head's output by mask[h] (a list of `lin_heads` floats, or None for no mask) before o_proj.
        A zero silences a head completely: no output, and so no gradient for its q/k/v rows, o_proj columns,
        gate row or gain. For experiments (config.BRANCH_ZERO_HEADS); not saved with the model."""
        if mask is not None and len(mask) != self.heads:
            raise ValueError(f"head mask has {len(mask)} entries for {self.heads} heads")
        self._head_mask = None if mask is None else [float(m) for m in mask]
        self._head_mask_on = {}

    def _mask_at(self, device):
        if device not in self._head_mask_on:
            self._head_mask_on[device] = torch.tensor(self._head_mask, dtype=torch.float32, device=device)
        return self._head_mask_on[device]

    @property
    def half_life(self):
        """[H] fp32, in tokens. Not a parameter and not saved."""
        return self._half_life_at(self.g.device)

    def _half_life_at(self, device):
        if device not in self._half_life_on:
            self._half_life_on[device] = torch.tensor(self._half_life, dtype=torch.float32, device=device)
        return self._half_life_on[device]

    def forward_on(self, device, x0, doc_pos, token_mask, conv_pos=None):
        """forward() computed on another GPU, for training and eval (no cache). The input and every
        parameter are copied there first, differentiably, so the gradients land on the parameters where
        they live. The result stays on `device`: move it back with to_device only when it is needed, and
        the branch runs alongside whatever the caller queues on its own GPU in between."""
        if BRANCH_WEIGHT_CACHE and torch.is_grad_enabled():
            weights = self._cached_weights(device)
        else:
            weights = {n: to_device(p, device, host_wait_back=True) for n, p in self.named_parameters()}
        x0 = to_device(x0, device, host_wait_back=True)
        doc_pos = to_device(doc_pos, device)
        token_mask = None if token_mask is None else to_device(token_mask, device)
        conv_pos = None if conv_pos is None else to_device(conv_pos, device)
        return self(x0, None, doc_pos, token_mask, weights=weights, conv_pos=conv_pos)

    def _cached_weights(self, device):
        """This branch's parameters on `device` as leaves, copied once per optimizer step (see BRANCH_WEIGHT_CACHE)."""
        cache = getattr(self, "_remote_weights", None)
        if cache is None:
            cache = self._remote_weights = {}
        out = {}
        for name, p in self.named_parameters():
            ent = cache.get(name)
            if ent is None or ent[1] != _REMOTE_GEN[0] or ent[0].device != device:
                if ent is not None and ent[0].grad is not None:
                    raise RuntimeError("remote branch weight gradients were not flushed (flush_remote_grads) before the next step")
                ent = cache[name] = (_hop(p.detach(), device).requires_grad_(True), _REMOTE_GEN[0])
            out[name] = ent[0]
        _CACHED_BRANCHES.add(self)
        return out

    def _sub(self, name, weights, *args):
        """Submodule `name` applied to args, with its parameters taken from `weights` when given."""
        module = getattr(self, name)
        if weights is None:
            return module(*args)
        return functional_call(module, {k: weights[f"{name}.{k}"] for k, _ in module.named_parameters()}, args)

    def forward(self, x0, cache: Cache | None, doc_pos, token_mask, weights=None, S_init=None, drop=0, return_state=False,
                conv_pos=None):
        """`weights`: parameter name -> tensor to use in its place (forward_on's copies). `conv_pos` [B, T of x0]:
        document masking for the conv (documents.py); the state already restarts wherever doc_pos is 1.
        `S_init`, `drop`, `return_state` are for forward_segmented: the state carried in from the previous
        segment, the number of leading tokens of x0 that only supply the conv's context (their outputs are
        discarded, and `doc_pos` covers only the tokens after them), and whether to return (out, S)."""
        B, H, dk = x0.shape[0], self.heads, self.head_dim
        gain, g = (self.gain, self.g) if weights is None else (weights["gain"], weights["g"])
        u = self._sub("conv", weights, self._sub("norm", weights, x0), cache, token_mask, conv_pos)
        if drop:
            u = u[:, drop:]
        T = u.shape[1]
        q, k, v = (self._sub(proj, weights, u).view(B, T, H, dk) for proj in ("q_proj", "k_proj", "v_proj"))
        if cache is not None:
            layer = cache.layers[self.layer_idx]
            if layer.is_recurrent_states_initialized[0]:
                S_init = layer.recurrent_states[0]
        with torch.autocast(device_type=x0.device.type, enabled=False):
            # CHUNK_MANUAL (V100 switch, 2026-12-04): the raw projections go into the recurrence, which normalizes them
            # itself and keeps only the raw (fp16) copies for backward (VRAM); it then also takes precedence over fla.
            raw = CHUNK_MANUAL and self.rule in ("gated_delta", "kda") and cache is None and token_mask is None and q.is_cuda
            if not raw:
                q, k, v = F.normalize(q.float(), dim=-1, eps=1e-6), F.normalize(k.float(), dim=-1, eps=1e-6), v.float()
            lam_h = math.log(2) / self._half_life_at(x0.device)
            if self.rule in ("gated_delta", "kda"):
                dt_bias = self.dt_bias if weights is None else weights["dt_bias"]
                x = self._sub("a_proj", weights, u).float() + dt_bias.float()                  # [B, T, H]
                if self.rule == "kda":                                                         # [B, T, H, dk]
                    aup = self._sub("a_up", weights, self._sub("a_down", weights, u)).view(B, T, H, dk)
                    from . import gated_delta_manual
                    if raw and gated_delta_manual.FUSED:     # the fused gate kernel takes the parts (kda_manual.KDAGate,
                        lam = (x.contiguous(), aup, lam_h.float().contiguous())   # made in _recurrence, outside compile)
                    else:
                        lam = lam_h[:, None] * F.softplus(x[..., None] + aup.float()) / math.log(2)
                else:
                    lam = lam_h * F.softplus(x) / math.log(2)
                beta = torch.sigmoid(self._sub("b_proj", weights, u).float())
                o, S = _recurrence(q, k, v, lam, beta, doc_pos, S_init, self.chunk, cache is None and token_mask is None, raw)
            else:
                o, S = _recurrence(q, k, v, lam_h, None, doc_pos, S_init, self.chunk, False)
            y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps) * gain.float()
        if self.head_gate is not None:
            y = y * torch.sigmoid(self._sub("head_gate", weights, u).float())[..., None]  # [B, T, H, 1]; per token, so nothing to cache
        if self._head_mask is not None:
            y = y * self._mask_at(y.device)[:, None]                                       # [H, 1] against [B, T, H, dk]
        if cache is not None:
            cache.update_recurrent_state(S, self.layer_idx, state_idx=0)
        out = g.float() * self._sub("o_proj", weights, y.reshape(B, T, H * dk).to(self.o_proj.weight.dtype)).float()
        if self.record_stats:
            self.stats = {"pre_norm_max": o.detach().abs().amax(dim=(1, 2, 3)), "state_max": S.detach().abs().amax(dim=(1, 2, 3)),
                          "out_rms": out.detach().pow(2).mean(dim=(1, 2)).sqrt()}
        return (out, S) if return_state else out

    def _segment(self, x_ext, S_in, doc_pos, conv_pos=None, *, drop):
        out, S = self.forward(x_ext, None, doc_pos, None, S_init=S_in, drop=drop, return_state=True, conv_pos=conv_pos)
        return out.to(x_ext.dtype), S

    def forward_segmented(self, x0, doc_pos, segment, pool=None, conv_pos=None):
        """forward() without a cache, `segment` tokens at a time, for sequences whose whole-sequence activations
        do not fit (the branch needs ~100 MiB per 1k tokens in forward plus backward). The recurrent state is
        carried from one segment to the next, the conv gets its (width - 1) tokens of context by overlapping
        the segments, and with `pool` every segment is checkpointed with its input in pinned host memory, so
        backward only ever holds one segment. The result equals forward()'s: the segment is a multiple of
        the chunk, so the chunk boundaries are the same. Returns [B, T, d] in x0's dtype."""
        B, T, _ = x0.shape
        segment = max(self.chunk, segment // self.chunk * self.chunk)
        context = self.conv.width - 1
        outs, S = [], None
        for start in range(0, T, segment):
            end, lo = min(start + segment, T), max(0, start - context)
            run = functools.partial(self._segment, drop=start - lo)
            extra = () if conv_pos is None else (conv_pos[:, lo:end],)
            if pool is not None:
                out, S = offload_checkpoint(run, pool, x0[:, lo:end], S, doc_pos[:, start:end], *extra)
            else:
                out, S = run(x0[:, lo:end], S, doc_pos[:, start:end], *extra)
            outs.append(out)
        return torch.cat(outs, 1)
