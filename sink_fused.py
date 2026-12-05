"""The attention sink's rescaling around the memory-efficient attention kernel, fused (2026-12-04).

sdpa._window_attention adds a learned per-head sink to the kernel's output O and log-sum-exp l:
    total = logaddexp(l, s),   O' = O * exp(l - total)            (forward)
    dot_i = <dO_i, O'_i>,      dsink = -sum_i exp(s - total_i) dot_i   (backward; the kernel's backward also needs dO
                                                                        contiguous)
Eagerly that is 5-6 full-size passes (fp16 -> fp32 copies, products, a cast back, a contiguous copy of dO) and ~10
launches per call, 912 + 912 calls per stage-4 step on the V100s. Here: one Triton kernel each way, reading every
element once. Same maths in fp32 (libdevice exp / log1p, the formula torch.logaddexp uses); results equal the eager
path's up to fp32 rounding (the fp16 output to 1 step at most; dq/dk/dv bit for bit, given the same inputs).
BUDGIE_SINK_FUSED=0: the eager path.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    TRITON_ERROR = None
except Exception as e:                     # no Triton: the eager path
    TRITON_ERROR = f"{type(e).__name__}: {e}"

ON = os.environ.get("BUDGIE_SINK_FUSED", "1") == "1"
ROWS = 16


def usable(out):
    """out [B, T, H, D] from the kernel: CUDA, contiguous, fp16 / bf16 / fp32."""
    return ON and TRITON_ERROR is None and out.is_cuda and out.is_contiguous() and out.dim() == 4


if TRITON_ERROR is None:
    @triton.jit
    def _fwd_kernel(OUT, LSE, SINK, Y, TOTAL, N, T, H, s_lb, s_lh, s_lt,
                    D: tl.constexpr, BD: tl.constexpr, ROWS: tl.constexpr):
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)          # rows of out [B, T, H, D]: r = (b * T + t) * H + h
        live = r < N
        h = r % H
        t = (r // H) % T
        b = r // (H * T)
        lse = tl.load(LSE + b * s_lb + h * s_lh + t * s_lt, mask=live, other=0.0).to(tl.float32)
        s = tl.load(SINK + h, mask=live, other=0.0).to(tl.float32)
        m = tl.maximum(lse, s)
        total = m + libdevice.log1p(libdevice.exp(-tl.abs(lse - s)))      # torch.logaddexp
        f = libdevice.exp(lse - total)
        d = tl.arange(0, BD)
        cell = live[:, None] & (d[None, :] < D)
        o = tl.load(OUT + r[:, None] * D + d[None, :], mask=cell, other=0.0).to(tl.float32)
        tl.store(Y + r[:, None] * D + d[None, :], (o * f[:, None]).to(Y.dtype.element_ty), mask=cell)
        tl.store(TOTAL + (b * H + h) * T + t, total, mask=live)           # [B, H, T] contiguous

    @triton.jit
    def _bwd_kernel(G, OUT, TOTAL, SINK, GC, W, N, T, H, g_b, g_t, g_h, g_d,
                    D: tl.constexpr, BD: tl.constexpr, ROWS: tl.constexpr, COPY: tl.constexpr):
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        live = r < N
        h = r % H
        t = (r // H) % T
        b = r // (H * T)
        d = tl.arange(0, BD)
        cell = live[:, None] & (d[None, :] < D)
        g = tl.load(G + (b * g_b + t * g_t + h * g_h)[:, None] + d[None, :] * g_d, mask=cell, other=0.0)
        if COPY:                                                          # dO for the kernel's backward, contiguous
            tl.store(GC + r[:, None] * D + d[None, :], g, mask=cell)
        o = tl.load(OUT + r[:, None] * D + d[None, :], mask=cell, other=0.0).to(tl.float32)
        dot = tl.sum(g.to(tl.float32) * o, axis=1)
        total = tl.load(TOTAL + (b * H + h) * T + t, mask=live, other=0.0)
        s = tl.load(SINK + h, mask=live, other=0.0).to(tl.float32)
        tl.store(W + r, libdevice.exp(s - total) * dot, mask=live)       # the sink's share x <dO, O>, per row


def forward(out, lse, sinks):
    """(out * exp(lse - total) in out's dtype [B, T, H, D], total [B, H, T] fp32), total = logaddexp(lse, sinks)."""
    B, T, H, D = out.shape
    y = torch.empty_like(out)
    total = torch.empty(B, H, T, dtype=torch.float32, device=out.device)
    n = B * T * H
    _fwd_kernel[(triton.cdiv(n, ROWS),)](out, lse, sinks, y, total, n, T, H, *lse.stride(),
                                         D=D, BD=triton.next_power_of_2(D), ROWS=ROWS)
    return y, total


def backward(grad, out, total, sinks):
    """(grad contiguous [B, T, H, D], dsink [H] in sinks' dtype)."""
    B, T, H, D = out.shape
    copy = not grad.is_contiguous()
    gc = torch.empty_like(out, dtype=grad.dtype) if copy else grad
    w = torch.empty(B, T, H, dtype=torch.float32, device=out.device)
    n = B * T * H
    _bwd_kernel[(triton.cdiv(n, ROWS),)](grad, out, total, sinks, gc, w, n, T, H, *grad.stride(),
                                         D=D, BD=triton.next_power_of_2(D), ROWS=ROWS, COPY=copy)
    return gc, (-w.sum((0, 1))).to(sinks.dtype)
