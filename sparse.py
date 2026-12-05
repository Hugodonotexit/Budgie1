"""Compressed + selected global attention (config.sparse_global), after NSA (Yuan et al. 2025) and DeepSeek's CSA.

A query at absolute position t, in query group G = t // group (positions G*group .. G*group + group - 1), attends in
ONE softmax (with the layer's learned sink) over

    compressed   every block j of `compress` (m) keys that ends before the group starts (j < G*group // m), pooled
                 into one key and one value: a softmax over the block's keys of (k . pool_score[h]) weights both
                 (pool_score starts at 0 = the mean), and the pooled key is rescaled to the weighted mean RMS of
                 the keys it pools, so it scores on the same scale as a single key;
    selected     the `select` blocks with the highest score S_{G-1}[j], every key of them exactly, where S_{G-1} is
                 the softmax over the compressed blocks summed over all heads and over the queries of the PREVIOUS
                 group. Only blocks that end before the local window are candidates (j < (G*group - local) // m),
                 and local >= group, so the previous group saw every candidate;
    local        the keys G*group - local .. t exactly.

The three sets do not overlap except that a selected block is also in the compressed set. Selection is decided by
earlier queries only, so the layer is causal and a cached decode reproduces a full forward exactly. The score
needs no extra parameters or loss: the compressed attention is trained by the language-model loss, and blocks it
attends to are what gets selected (NSA's argument). top-k itself has no gradient.

Cost per query: (t / m) + select * m + local + group keys, so ~16k + 1k + 144 at 1M with the defaults (m 64,
select 16, local 128, group 16) instead of ~512k for a dense global layer. Attention scores are materialized, a
bounded number of query groups at a time (BUDGET), so this needs no custom kernel; with grad enabled each batch of
groups is checkpointed when there is more than one.

With the "sparse_flex" kernel (kernels.py) a forward from position 0 with no padding (training, eval) runs the same
attention through FlexAttention instead (flex_sparse_attention): the selection is computed exactly as above, then
one fused kernel attends over [exact keys | pooled keys | sink], with the selection, the local window, the visible
pooled blocks and the sink expressed as a block-sparse mask, so no attention scores are materialized.
"""

import functools
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import kernels

# attention-score (and gathered K/V) elements per batch of query groups; with grad on, batches are checkpointed whenever
# more than one is needed, so a budget that covers the whole sequence saves the recompute (and costs that memory).
# BUDGIE_SPARSE_BUDGET overrides (2026-11-29, V100 speed work).
BUDGET = int(os.environ.get("BUDGIE_SPARSE_BUDGET", 1 << 25))
NEG = float("-inf")


def compress_kv(k, v, pool_score, m, key_ok=None, eps=1e-6):
    """k, v [B, kv_heads, Tk, D] -> pooled keys and values [B, kv_heads, Tk // m, D] in the compute dtype of q's
    softmax (fp32, or fp64 for fp64 inputs), and blk_ok [B, Tk // m] (None without padding): False for a block
    with no real key. pool_score [kv_heads, D]; key_ok [B, Tk] marks real keys. Blocks are independent, so a
    slice of whole blocks gives the same blocks as the whole sequence."""
    B, Hkv, Tk, D = k.shape
    nb = Tk // m
    acc = torch.promote_types(k.dtype, torch.float32)
    kb = k[:, :, :nb * m].reshape(B, Hkv, nb, m, D).to(acc)
    vb = v[:, :, :nb * m].reshape(B, Hkv, nb, m, D).to(acc)
    logit = torch.einsum("bhnmd,hd->bhnm", kb, pool_score.to(acc))
    blk_ok = None
    if key_ok is not None:
        okb = key_ok[:, :nb * m].reshape(B, 1, nb, m)
        blk_ok = okb.any(-1)[:, 0]
        logit = logit.masked_fill(~okb, NEG).masked_fill(~okb.any(-1, keepdim=True), 0.0)
        w = torch.softmax(logit, -1) * okb
    else:
        w = torch.softmax(logit, -1)
    pk = torch.einsum("bhnm,bhnmd->bhnd", w, kb)
    target = (w * kb.pow(2).mean(-1).add(eps).sqrt()).sum(-1)              # weighted mean RMS of the pooled keys
    kc = pk * (target / pk.pow(2).mean(-1).add(eps).sqrt())[..., None]
    vc = torch.einsum("bhnm,bhnmd->bhnd", w, vb)
    return kc, vc, blk_ok


def _fit(S, nb):
    return S[..., :nb] if S.shape[-1] >= nb else F.pad(S, (0, nb - S.shape[-1]))


def _visible_blocks(pos, g, m):
    """Compressed blocks j < this are visible to a query at position pos (any int tensor)."""
    return torch.div(pos, g, rounding_mode="floor") * g // m


@torch.no_grad()
def group_sums(q, pos0, kc, blk_ok, scale, g, m, q_ok, G0, nG):
    """Per query group G0 .. G0 + nG - 1: the sum over its queries (at positions pos0 .. pos0 + T - 1; others of the
    group contribute elsewhere) and over all heads of each query's softmax over the compressed blocks it sees.
    q [B, H, T, D]; returns [B, nG, nb] in the softmax dtype."""
    B, H, T, D = q.shape
    Hkv, nb = kc.shape[1], kc.shape[2]
    out = kc.new_zeros(B, nG, nb, dtype=torch.promote_types(kc.dtype, torch.float32))
    if nb == 0 or T == 0:
        return out
    rep = H // Hkv
    kcq = kc.to(q.dtype)
    blocks = torch.arange(nb, device=q.device)
    step = max(1, BUDGET // max(1, B * H * nb))
    for s in range(0, T, step):
        e = min(T, s + step)
        pos = torch.arange(pos0 + s, pos0 + e, device=q.device)
        lg = torch.einsum("bhrtd,bhnd->bhrtn", q[:, :, s:e].reshape(B, Hkv, rep, e - s, D), kcq).to(out.dtype) * scale
        mask = (blocks[None, :] < _visible_blocks(pos, g, m)[:, None])[None, None, None]
        if blk_ok is not None:
            mask = mask & blk_ok[:, None, None, None, :]
        any_ = mask.any(-1, keepdim=True)
        p = torch.softmax(lg.masked_fill(~mask, NEG).masked_fill(~any_, 0.0), -1) * any_
        p = p.sum((1, 2))                                                   # [B, t, nb]
        if q_ok is not None:
            p = p * q_ok[:, s:e, None].to(p.dtype)
        # the queries' groups are consecutive: pad to whole groups and sum, instead of index_add_ with a computed index
        # (2026-12-04: that indirect index_put fused with the iota/div masks above is what inductor, torch 2.13, fails
        # on, "vr must not be None for symbol q0", leaving the whole selection code of sparse_attention eager)
        a = (pos0 + s) % g
        k = (a + e - s + g - 1) // g
        j0 = (pos0 + s) // g - G0
        p = F.pad(p, (0, 0, a, k * g - a - (e - s))).reshape(B, k, g, nb).sum(2)
        out[:, j0:j0 + k] += p
    return out


def _gather_eager(x, tok):
    """x [B, Hkv, Tk, D], tok [B, nG, L] -> [B, Hkv, nG, L, D]. torch.gather with an expanded index gives exactly the
    values and gradients of the old x[bidx, :, tok].permute(0, 3, 1, 2, 4)."""
    B, Hkv, _, D = x.shape
    _, nG, L = tok.shape
    idx = tok.reshape(B, 1, nG * L, 1).expand(B, Hkv, nG * L, D)
    return torch.gather(x, 2, idx).view(B, Hkv, nG, L, D)


# The gather must stay out of inductor's fusion (2026-11-28): inductor (torch 2.13) fails on it fused into
# _attend_groups' graph ("vr must not be None for symbol q1", a loop variable missing from ir.py's default loop body).
# It was first kept out with torch.compiler.disable, but that is a graph break, and a graph break inside the
# checkpoint() that sparse_attention wraps _attend_groups in makes dynamo run the WHOLE checkpointed function eagerly
# (every sparse-global layer at 4096 tokens: ~300 eager ops and ~370 copies per micro batch, forward + recompute +
# backward; 2026-12-04, gdn_v100/copy_trace.py). As a custom op it is one opaque node instead: no fusion, no graph
# break. Forward torch.gather, backward the scatter-add torch.gather's own autograd does. BUDGIE_SPARSE_GATHER_OP=0:
# the old disabled function.
@torch.library.custom_op("budgie::gather_tokens", mutates_args=())
def _gather_op(x: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return _gather_eager(x, tok)


@_gather_op.register_fake
def _(x, tok):
    B, Hkv, _, D = x.shape
    _, nG, L = tok.shape
    return x.new_empty(B, Hkv, nG, L, D)


@torch.library.custom_op("budgie::gather_tokens_backward", mutates_args=())
def _gather_op_backward(grad: torch.Tensor, tok: torch.Tensor, Tk: int) -> torch.Tensor:
    B, Hkv, nG, L, D = grad.shape
    idx = tok.reshape(B, 1, nG * L, 1).expand(B, Hkv, nG * L, D)
    return grad.new_zeros(B, Hkv, Tk, D).scatter_add_(2, idx, grad.reshape(B, Hkv, nG * L, D))


@_gather_op_backward.register_fake
def _(grad, tok, Tk):
    B, Hkv, _, _, D = grad.shape
    return grad.new_empty(B, Hkv, Tk, D)


def _gather_setup(ctx, inputs, output):
    x, tok = inputs
    ctx.save_for_backward(tok)
    ctx.Tk = x.shape[2]


def _gather_backward(ctx, grad):
    (tok,) = ctx.saved_tensors
    return _gather_op_backward(grad.contiguous(), tok, ctx.Tk), None


_gather_op.register_autograd(_gather_backward, setup_context=_gather_setup)

GATHER_OP = os.environ.get("BUDGIE_SPARSE_GATHER_OP", "1") == "1"
_gather = _gather_op if GATHER_OP else torch.compiler.disable(_gather_eager)


def _attend_groups(qg, k, v, kc, vc, c_mask, tok, tok_ok, locc, loc_ok, sinks, scale):
    """One batch of query groups. qg [B, Hkv, rep, nG, g, D]; c_mask [B|1, nG, nb]; tok, tok_ok [B, nG, L] or None;
    locc [nG, Lw] (clamped local key positions); loc_ok [B|1, nG, g, Lw]. Returns [B, Hkv, rep, nG, g, D]."""
    B, Hkv, rep, nG, g, D = qg.shape
    cd = qg.dtype
    acc = torch.promote_types(cd, torch.float32)
    logits, values = [], []
    if sinks is not None:
        logits.append(sinks.to(acc).view(1, Hkv, rep, 1, 1, 1).expand(B, Hkv, rep, nG, g, 1))
        values.append(None)
    if kc.shape[2]:
        lc = torch.einsum("bhrngd,bhjd->bhrngj", qg, kc.to(cd)).to(acc) * scale
        logits.append(lc.masked_fill(~c_mask[:, None, None, :, None, :], NEG))
        values.append(("c", vc.to(cd)))
    if tok is not None:
        ks, vs = _gather(k, tok), _gather(v, tok)
        ls = torch.einsum("bhrngd,bhnld->bhrngl", qg, ks.to(cd)).to(acc) * scale
        logits.append(ls.masked_fill(~tok_ok[:, None, None, :, None, :], NEG))
        values.append(("g", vs.to(cd)))
    if GATHER_OP:                                   # the same indirect indexing as the selected tokens: same custom op
        lb = locc[None].expand(B, -1, -1)
        kl, vl = _gather(k, lb), _gather(v, lb)                              # [B, Hkv, nG, Lw, D]
    else:
        kl, vl = k[:, :, locc], v[:, :, locc]
    ll = torch.einsum("bhrngd,bhnld->bhrngl", qg, kl.to(cd)).to(acc) * scale
    logits.append(ll.masked_fill(~loc_ok[:, None, None], NEG))
    values.append(("g", vl.to(cd)))
    lg = torch.cat(logits, -1)
    any_ = (lg > NEG).any(-1, keepdim=True)
    p = torch.softmax(lg.masked_fill(~any_, 0.0), -1) * any_
    out, at = 0, 0
    for part, val in zip(logits, values):
        w = part.shape[-1]
        pp = p[..., at:at + w].to(cd)
        at += w
        if val is None:
            continue                                                        # the sink's value is zero
        kind, vv = val
        out = out + (torch.einsum("bhrngj,bhjd->bhrngd", pp, vv) if kind == "c" else torch.einsum("bhrngl,bhnld->bhrngd", pp, vv))
    return out


def sparse_attention(q, k, v, kc, vc, blk_ok, *, p0, spec, sinks, scale, key_ok=None, q_ok=None, state=None):
    """q [B, H, T, D]: queries at absolute positions p0 .. p0 + T - 1. k, v [B, kv_heads, p0 + T, D]: the keys of
    positions 0 .. p0 + T - 1 (not expanded to H heads). kc, vc, blk_ok: compress_kv of them (whole blocks; extra
    blocks past p0 + T are ignored). key_ok [B, p0 + T] / q_ok [B, T]: real (non-pad) keys / queries, or None.
    state: what the queries before p0 left for selection (from a previous call), required when p0 is not 0:
    (group, S of the group before it, partial S of that group). Returns (output [B, H, T, D], state after the call)."""
    m, n, g, W = spec["compress"], spec["select"], spec["group"], spec["local"]
    B, H, T, D = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    if Tk != p0 + T:
        raise ValueError(f"sparse attention needs the keys of positions 0 .. {p0 + T - 1}, got {Tk}")
    rep = H // Hkv
    nb = min(kc.shape[2], Tk // m)
    kc, vc = kc[:, :, :nb], vc[:, :, :nb]
    blk_ok = None if blk_ok is None else blk_ok[:, :nb]
    dev = q.device
    G0, G1 = p0 // g, (p0 + T - 1) // g
    nG = G1 - G0 + 1

    # selection scores: S_{G-1} for every group G0 .. G1
    C = group_sums(q, p0, kc, blk_ok, scale, g, m, q_ok, G0, nG)
    if state is None:
        if p0:
            raise ValueError("sparse attention after position 0 needs the selection state of the earlier tokens")
        prev, part = C.new_zeros(B, nb), C.new_zeros(B, nb)
    else:
        grp, prev, part = state
        prev, part = _fit(prev.to(C.dtype), nb), _fit(part.to(C.dtype), nb)
        if grp == G0 - 1 and p0 % g == 0:
            prev, part = part, torch.zeros_like(part)
        elif grp != G0:
            raise ValueError(f"sparse attention state is for query group {grp}, but these queries start in group {G0}")
    C[:, 0] += part
    S_before = torch.cat([prev[:, None], C[:, :-1]], 1)                    # [B, nG, nb]
    new_state = (G1, S_before[:, -1].clone(), C[:, -1].clone())

    gs = torch.arange(G0, G1 + 1, device=dev) * g                          # each group's first position
    blocks = torch.arange(nb, device=dev)
    # block j is whole before position x  <=>  j < x // m  <=>  (j + 1) * m <= x (any int x): no floor division of an
    # index for inductor to propagate (2026-12-04: the clamp_min + // form of cand fused into the masked topk input was
    # what made inductor, torch 2.13, fail with "vr must not be None for symbol q0", leaving this function eager)
    ends = (blocks[None, :] + 1) * m
    c_mask = (ends <= gs[:, None])[None]                                    # [1, nG, nb]
    if blk_ok is not None:
        c_mask = c_mask & blk_ok[:, None]
    nsel = min(n, nb)
    tok = tok_ok = top = idx = None
    if nsel:
        cand = (ends <= (gs - W)[:, None])[None]
        if blk_ok is not None:
            cand = cand & blk_ok[:, None]
        top, idx = S_before.masked_fill(~cand, NEG).topk(nsel, -1)        # [B, nG, nsel]
    if p0 == 0 and key_ok is None and q_ok is None and blk_ok is None and use_flex(q, spec):
        sel = None if idx is None else torch.zeros(B, nG, nb, dtype=torch.bool, device=dev).scatter_(2, idx, top > NEG)
        return flex_sparse_attention(q, k, v, kc, vc, sel, spec, sinks, scale), new_state
    if nsel:
        tok = (idx[..., None] * m + torch.arange(m, device=dev)).reshape(B, nG, nsel * m)
        tok_ok = (top > NEG)[..., None].expand(B, nG, nsel, m).reshape(B, nG, nsel * m)
        if key_ok is not None:
            tok_ok = tok_ok & key_ok.gather(1, tok.reshape(B, -1)).reshape(B, nG, -1)
    loc = gs[:, None] - W + torch.arange(W + g, device=dev)[None]          # [nG, Lw]
    qpos = gs[:, None] + torch.arange(g, device=dev)[None]                 # [nG, g]
    loc_ok = ((loc >= 0) & (loc < Tk))[:, None, :] & (loc[:, None, :] <= qpos[:, :, None])   # [nG, g, Lw]
    locc = loc.clamp(0, Tk - 1)
    loc_ok = loc_ok[None]
    if key_ok is not None:
        loc_ok = loc_ok & key_ok[:, locc][:, :, None, :]

    front, back = p0 - G0 * g, (G1 + 1) * g - (p0 + T)
    qg = F.pad(q, (0, 0, front, back)).reshape(B, Hkv, rep, nG, g, D)
    L = tok.shape[-1] if tok is not None else 0
    per_group = B * H * g * (1 + nb + L + W + g) + 2 * B * Hkv * (L + W + g) * D
    step = max(1, BUDGET // per_group)
    args = (qg, k, v, kc, vc, c_mask, tok, tok_ok, locc, loc_ok, sinks, scale, nG, step)
    if GATHER_OP and SEPARATE_COMPILE and torch.compiler.is_compiling():
        out = _attend_chunks_compiled(*args)            # its own compiled graph (see _attend_chunks_compiled)
    else:
        out = _attend_chunks(*args, _attend_groups)
    out = out.reshape(B, H, nG * g, D)[:, :, front:front + T]
    return out.to(q.dtype), new_state


def _attend_chunks(qg, k, v, kc, vc, c_mask, tok, tok_ok, locc, loc_ok, sinks, scale, nG, step, fn):
    """_attend_groups over the query groups, `step` groups at a time, each chunk checkpointed when there is more than
    one (its scores are recomputed in backward instead of kept). Returns [B, Hkv, rep, nG, g, D]."""
    outs = []
    for a in range(0, nG, step):
        z = min(nG, a + step)
        args = (qg[:, :, :, a:z], k, v, kc, vc, c_mask[:, a:z], None if tok is None else tok[:, a:z],
                None if tok is None else tok_ok[:, a:z], locc[a:z], loc_ok[:, a:z], sinks, scale)
        if torch.is_grad_enabled() and nG > step:
            outs.append(checkpoint(fn, *args, use_reentrant=False))
        else:
            outs.append(fn(*args))
    return torch.cat(outs, 3)


# Inside a compiled decoder layer (2026-12-04): _attend_groups traced into the layer's graph fuses with the selection
# code before it, and inductor (torch 2.13) fails on that fusion ("vr must not be None for symbol q0", index
# propagation through an indirect index), which left the whole call eager. So the chunk loop is a graph break of its
# own and _attend_groups runs as a separately compiled function (one graph per chunk shape) under checkpoint: the
# attention maths compiled, the selection code compiled with the layer, nothing fused across. Eager callers (no
# compiled layer) keep the plain function. BUDGIE_SPARSE_SEPARATE_COMPILE=0: _attend_groups traced into the layer.
SEPARATE_COMPILE = os.environ.get("BUDGIE_SPARSE_SEPARATE_COMPILE", "1") == "1"


@functools.cache
def _attend_groups_compiled():
    return torch.compile(_attend_groups, dynamic=False)


@torch.compiler.disable
def _attend_chunks_compiled(*args):
    return _attend_chunks(*args, _attend_groups_compiled())


def initial_state(q_before, p0, kc, blk_ok, scale, spec, q_ok=None):
    """The state for queries starting at p0 (a multiple of `group`), from the queries of the group just before it,
    q_before [B, H, group, D] at positions p0 - group .. p0 - 1. None when p0 is 0."""
    if p0 == 0:
        return None
    g, m = spec["group"], spec["compress"]
    if p0 % g or q_before.shape[2] != g:
        raise ValueError(f"initial_state needs p0 a multiple of {g} and the {g} queries before it")
    nb = min(kc.shape[2], p0 // m)
    S = group_sums(q_before, p0 - g, kc[:, :, :nb], None if blk_ok is None else blk_ok[:, :nb], scale, g, m, q_ok, p0 // g - 1, 1)
    return p0 // g - 1, torch.zeros_like(S[:, 0]), S[:, 0]


# ---------------------------------------------------------------------------
# FlexAttention path
# ---------------------------------------------------------------------------
# The keys are laid out as [exact keys, padded to whole tiles | pooled keys, padded | one tile holding the sink], so
# one softmax covers all four sets, as in _attend_groups. The block mask is built tile by tile from the structure
# (never a dense T x T mask): a query tile needs the exact-key tiles of its local window and of every block its
# groups selected, the pooled tiles its groups can see, and the sink tile. Pooled tiles that every query of the tile
# sees whole are "full" (no mask evaluated); everything else is partial and goes through mask_mod.

FLEX_BLOCK = 128            # tile size of the block mask; must be a multiple of `group` and `compress`
FLEX_FORCE = False          # tests: use the FlexAttention path on any device (eager flex on the CPU)
FLEX_KERNEL_OPTIONS = json.loads(os.environ["BUDGIE_FLEX_OPTIONS"]) if os.environ.get("BUDGIE_FLEX_OPTIONS") else None


def use_flex(q, spec):
    """Whether sparse_attention takes the FlexAttention path for these queries."""
    fits = FLEX_BLOCK % spec["group"] == 0 and FLEX_BLOCK % spec["compress"] == 0
    return fits and (FLEX_FORCE or kernels.use("sparse_flex", q))


@functools.cache
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention, dynamic=False)


def _tile_blocks(mask):
    """[B, nQt, nKt] bool -> (num [B, 1, nQt], indices [B, 1, nQt, nKt]) int32, the True tiles first."""
    num = mask.sum(-1, dtype=torch.int32)[:, None]
    idx = torch.argsort((~mask).to(torch.uint8), dim=-1, stable=True).to(torch.int32)[:, None]
    return num, idx


def flex_inputs(q, k, v, kc, vc, sel, spec, sinks):
    """Everything flex_sparse_attention hands to flex_attention: (q, k, v padded and concatenated, mask_mod,
    score_mod, partial tiles [B, nQt, nKt], full tiles, (query length, key length)). sel [B, nG, nb] bool: the
    blocks each query group selected (None if none can be)."""
    m, g, W, Bs = spec["compress"], spec["group"], spec["local"], FLEX_BLOCK
    B, H, T, D = q.shape
    Hkv, Tk, nb = k.shape[1], k.shape[2], kc.shape[2]
    dev, cd = q.device, q.dtype
    nQt, nEt, nCt = -(-T // Bs), -(-Tk // Bs), -(-nb // Bs)
    Tq, Te, Tc = nQt * Bs, nEt * Bs, nCt * Bs
    has_sink = sinks is not None
    sink_at = Te + Tc                                                       # the sink's key: a zero key and value
    KV = Te + Tc + (Bs if has_sink else 0)

    def keys(x, xc):
        parts = [F.pad(x.to(cd), (0, 0, 0, Te - Tk)), F.pad(xc.to(cd), (0, 0, 0, Tc - nb))]
        return torch.cat(parts + ([x.new_zeros(B, Hkv, Bs, D, dtype=cd)] if has_sink else []), 2)

    qq, kk, vv = F.pad(q, (0, 0, 0, Tq - T)), keys(k, kc), keys(v, vc)
    nG = -(-T // g)

    def mask_mod(b, h, q_idx, kv_idx):
        q_idx = torch.clamp(q_idx, max=T - 1)                               # padding queries: as the last real one
        start = q_idx // g * g                                              # the query's group's first position
        exact = kv_idx < Tk
        ok = exact & (kv_idx <= q_idx) & (kv_idx >= start - W)              # local window
        if sel is not None:
            blk = torch.clamp(kv_idx // m, max=nb - 1)
            grp = torch.clamp(q_idx // g, max=nG - 1)
            ok = ok | (exact & (kv_idx < nb * m) & sel[b, grp, blk])        # selected blocks
        if nb:
            j = kv_idx - Te
            ok = ok | ((j >= 0) & (j < nb) & (j < start // m))              # visible pooled blocks
        if has_sink:
            ok = ok | (kv_idx == sink_at)
        return ok

    score_mod = None
    if has_sink:
        sink = sinks.to(torch.promote_types(sinks.dtype, torch.float32))

        def score_mod(score, b, h, q_idx, kv_idx):
            return torch.where(kv_idx == sink_at, sink[h].to(score.dtype), score)

    # tiles
    qt = torch.arange(nQt, device=dev)
    et = torch.arange(nEt, device=dev)
    lo = (qt * Bs - W).clamp_min(0) // Bs                                   # a tile's first group starts at qt * Bs
    exact_t = ((et[None] >= lo[:, None]) & (et[None] <= qt[:, None]))[None].expand(B, nQt, nEt)
    if sel is not None:
        gpt, bpt = Bs // g, Bs // m
        s = F.pad(sel, (0, nEt * bpt - nb, 0, nQt * gpt - nG))
        exact_t = exact_t | s.view(B, nQt, gpt, nEt, bpt).any(4).any(2)
    ct = torch.arange(nCt, device=dev)
    g_first = qt * (Bs // g)
    g_last = torch.clamp((qt + 1) * (Bs // g), max=nG) - 1
    vis = lambda grp: torch.clamp(grp * g // m, max=nb)                     # pooled blocks a group sees
    comp_need = (ct[None] * Bs < vis(g_last)[:, None])[None].expand(B, nQt, nCt)
    comp_full = ((ct[None] + 1) * Bs <= vis(g_first)[:, None])[None].expand(B, nQt, nCt)
    sink_t = torch.full((B, nQt, 1 if has_sink else 0), True, device=dev)
    need = torch.cat([exact_t, comp_need, sink_t], -1)
    full = torch.cat([torch.zeros_like(exact_t), comp_full, torch.zeros_like(sink_t)], -1)
    return qq, kk, vv, mask_mod, score_mod, need & ~full, full, (Tq, KV)


def dense_flex(q, k, v, score_mod=None, block_mask=None, scale=None, enable_gqa=False, kernel_options=None, return_aux=None):
    """flex_attention's result computed densely with plain autograd ops, from the block mask's mask_mod alone (its
    tiles are not used): the CPU stand-in, since FlexAttention has no backward on the CPU. Every row must keep a key.
    return_aux=AuxRequest(lse=True): also the natural-log log-sum-exp of each row's scores, as flex_attention gives it."""
    from torch.nn.attention.flex_attention import AuxOutput, create_mask
    B, H, Tq, D = q.shape
    rep = H // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    score = (q @ k.transpose(-1, -2)).to(torch.promote_types(q.dtype, torch.float32)) * (D ** -0.5 if scale is None else scale)
    idx = lambda n, dim: torch.arange(n, device=q.device).view([-1 if d == dim else 1 for d in range(4)])
    if score_mod is not None:
        score = score_mod(score, idx(B, 0), idx(H, 1), idx(Tq, 2), idx(k.shape[2], 3))
    mask = create_mask(block_mask.mask_mod, B, 1, Tq, k.shape[2], device=q.device)
    score = score.masked_fill(~mask, NEG)
    out = (torch.softmax(score, -1).to(v.dtype) @ v).to(q.dtype)
    if return_aux is not None and return_aux.lse:
        return out, AuxOutput(lse=torch.logsumexp(score, -1), max_scores=None)
    return out


class _SinkGrad(torch.autograd.Function):
    """Identity on the attention output; gives the sink logits their gradient. The sink is a key whose value is zero
    and whose score is sinks[h] for every query, so with p = exp(sinks[h] - lse) its softmax weight,
    d loss / d sinks[h] = sum over batch and queries of p * (dO . 0 - dO . O) = -sum p * (dO . O).
    flex_attention would compute the same through score_mod's captured buffer, but that scatters into a dense
    [B, H, queries, keys] fp32 tensor (zeros_and_scatter -> index_put): ~0.3 s per call on the V100, ~40% of a step."""

    @staticmethod
    def forward(ctx, out, lse, sinks):
        ctx.save_for_backward(out, lse, sinks)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_out):
        out, lse, sinks = ctx.saved_tensors
        acc = torch.promote_types(sinks.dtype, torch.float32)
        p = torch.exp(sinks.to(acc)[None, :, None] - lse.to(acc))                         # [B, H, Tq]
        d = -(p * (grad_out.to(acc) * out.to(acc)).sum(-1)).sum((0, 2))
        return grad_out, None, d.to(sinks.dtype)


@torch.compiler.disable
def flex_sparse_attention(q, k, v, kc, vc, sel, spec, sinks, scale):
    """sparse_attention's result for queries 0 .. T-1 with no padding, through FlexAttention. Returns [B, H, T, D].
    Kept out of the compiled layer's graph (the block mask is built eagerly from small tile tensors) and run through
    its own compiled flex_attention: the same code the start-up check runs."""
    from torch.nn.attention.flex_attention import AuxRequest, BlockMask
    # the sink's gradient comes from _SinkGrad, not through score_mod (see there): flex_attention sees a constant
    sink_grad = sinks is not None and sinks.requires_grad and torch.is_grad_enabled()
    qq, kk, vv, mask_mod, score_mod, partial, full, lengths = flex_inputs(q, k, v, kc, vc, sel, spec,
                                                                          None if sinks is None else sinks.detach())
    block_mask = BlockMask.from_kv_blocks(*_tile_blocks(partial), *_tile_blocks(full), BLOCK_SIZE=FLEX_BLOCK,
                                          mask_mod=mask_mod, seq_lengths=lengths)
    fn = _compiled_flex() if q.is_cuda else dense_flex                      # FlexAttention has no CPU backward
    out = fn(qq, kk, vv, score_mod=score_mod, block_mask=block_mask, scale=scale, enable_gqa=kk.shape[1] != q.shape[1],
             kernel_options=FLEX_KERNEL_OPTIONS, **({"return_aux": AuxRequest(lse=True)} if sink_grad else {}))
    if sink_grad:
        out, aux = out
        out = _SinkGrad.apply(out, aux.lse.detach(), sinks)
    return out[:, :, :q.shape[2]]
