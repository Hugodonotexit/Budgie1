"""Optional fused kernels: Liger (RMSNorm, RoPE, cross entropy) and xformers (attention).

Everything here is off until switched on, and every call site keeps its plain PyTorch path, so a machine without
these packages (or a GPU a kernel does not support) runs the same model. Switch on with `configure(liger=True,
xformers=True)`, or per kernel (`configure(rms_norm=True)`), or with BUDGIE_KERNELS=liger,xformers in the environment.

    rms_norm   Liger RMSNorm: every RMSNorm / QKNorm.                                  (norms.py)
    rope       Liger RoPE: the rotary embedding of queries and keys.                   (rotary.py)
    loss       Liger fused linear cross entropy on every cluster of the adaptive       (head.py)
               softmax: summed for the training loss, per token for evaluation NLL.
               The logits are never built.
    embedding  Liger embedding lookup for the adaptive and n-gram tables.              (embeddings.py)
    attention  xformers memory-efficient attention (its CUTLASS kernel) in place of    (sdpa.py)
               the raw aten call behind the sink-merged window attention.
    flash      FlashAttention 2 (flash-attn) for the same window attention: its own    (sdpa.py)
               sliding window and bottom-right causal mask, fp16 / bf16, head_dim <= 256.
               Takes precedence over `attention`. Sm80+ (not the V100s). Without xformers it
               also runs the vision tower's block_attention (flash_attn_varlen_func, 2026-12-01).
    gated_delta  flash-linear-attention's chunk_gated_delta_rule (fused Triton kernels)  (retention.py)
               for the Gated DeltaNet branch, in place of the PyTorch chunked recurrence
               (its L x L triangular solve per chunk, uncompiled). Every document is its own
               sequence (cu_seqlens), so a document start resets the state exactly. Training
               and eval only: with a cache or padding the branch keeps the PyTorch path.
    sparse_flex  FlexAttention (torch) for the compressed + selected global layers:       (sparse.py)
               one fused block-sparse kernel over exact, pooled and sink keys instead of
               materialized scores. Forwards from position 0 with no padding only.
    vision_flex  FlexAttention for the vision tower's compressed + selected global       (vision.py)
               attention (images above dense_max_patches): flex_sparse_attention_2d, the
               image in window order, one block-sparse kernel instead of score chunks
               recomputed in backward (2026-12-01).

The vision tower (vision.py) uses two of them:

    rope       its 2-D rotary (rope_packed): the row and column angles fill the two    (vision.py)
               halves of the half-split convention, which is what Liger's kernel rotates.
    attention  its window and dense global attention (block_attention): every window   (vision.py)
               (or image) laid end to end with no padding, one xformers call with a
               block-diagonal mask, in place of padded windows and a boolean mask in SDPA.
               xformers picks its kernel (CUTLASS on the V100s, FlashAttention on Sm80+).

Liger's kernels are wrapped as `torch.library` custom ops (like causal-conv1d in convolution.py), so
torch.compile treats each as one opaque node instead of breaking the graph. Liger's RoPE rotates in place, so the
op rotates a copy; its RMSNorm runs with in_place=False, because the residual stream's gradient is shared.

Liger's other kernels have no counterpart in this architecture: the FFN is d -> w1 -> w2 -> w3 -> d with SiLU and a
centred dSiLU and no gate (no SwiGLU / GeGLU), there is no LayerNorm, no conditioning signal (modulated RMSNorm), no
standalone softmax (attention's is inside the fused kernel; the loss uses a logsumexp inside Liger's cross entropy),
and multi-token attention, sparsemax and mHC would each change the architecture (and the checkpoints). The int2 x int8
matmul (liger_kernel.ops.experimental.mm_int8int2) is forward-only (int8 activations times 2-bit ternary weights, int32
out, no scales, no backward), for BitNet-style models; this model trains fp16 weights, so it has nothing to feed it.
"""

import functools
import os

import torch
import torch.nn.functional as F
from transformers.utils import logging

logger = logging.get_logger(__name__)

try:
    from liger_kernel.ops import LigerEmbeddingFunction
    from liger_kernel.ops.rms_norm import _str_to_casting_mode, rms_norm_backward, rms_norm_forward
    from liger_kernel.ops.rope import rope_backward, rope_forward
    from liger_kernel.ops.utils import calculate_settings
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    LIGER_ERROR = None
except Exception as e:  # not installed, or built against another torch / triton
    LIGER_ERROR = f"{type(e).__name__}: {e}"


def _patch_liger_flce_backward():
    """Liger's fused linear cross entropy backward tests torch.equal(grad_output, torch.tensor(1.0)) to skip a
    rescale: two GPU-host syncs per call (82 per stage-4 step, 2026-12-04 SYNC_DEBUG). Always rescale instead; in
    training grad_output is the loss scale / token count, never 1.0, and x * 1.0 is exact anyway, so values are
    unchanged. Off with BUDGIE_FLCE_NOSYNC=0."""
    if LIGER_ERROR is not None or os.environ.get("BUDGIE_FLCE_NOSYNC", "1") != "1":
        return
    import triton
    from liger_kernel.ops import fused_linear_cross_entropy as flce
    if getattr(flce.fused_linear_cross_entropy_backward, "_budgie_nosync", False):
        return
    mul, block_max, warps = flce.element_mul_kernel, flce.MAX_FUSED_SIZE, 16 if flce.is_hip() else 32

    def backward(grad_output, grad_input, grad_weight, grad_bias):
        block = min(block_max, triton.next_power_of_2(grad_input.shape[1]))
        mul[(grad_input.shape[0],)](grad_input, grad_input.stride(-2), grad_output, grad_input.shape[1],
                                    BLOCK_SIZE=block, num_warps=warps)
        if grad_weight is not None:
            mul[(grad_weight.shape[0],)](grad_weight, grad_weight.stride(-2), grad_output, grad_weight.shape[1],
                                         BLOCK_SIZE=block, num_warps=warps)
        if grad_bias is not None:
            mul[(grad_bias.shape[0],)](grad_bias, grad_bias.stride(-1), grad_output, 1, BLOCK_SIZE=block, num_warps=warps)
        return grad_input, grad_weight, grad_bias

    backward._budgie_nosync = True
    flce.fused_linear_cross_entropy_backward = backward


_patch_liger_flce_backward()


def _patch_liger_flce_forward():
    """Liger's fused linear cross entropy forward, lean for the calls Budgie makes (2026-12-04): per token chunk it
    copied the loss slice onto itself (loss_1d[s:e] = loss_1d_slice, the same memory) and the input gradient into
    its slice (grad_input[s:e] = grad_logits @ weight), and it synced on target_mask.sum().item(), which only
    reduction="mean" reads. Here torch.mm writes the input gradient into its slice directly, the loss slice is left
    where the kernel wrote it, and there is no sync: 2 launches + 1 sync less per chunk, ~150 copies per stage-4 micro
    batch. Same kernels and the same order of operations otherwise: bitwise equal. Other arguments (bias, class
    weights, z-loss, label smoothing, accuracy, token scaling, "mean", no fp32 accumulation): Liger's own forward.
    Off with BUDGIE_FLCE_LEAN=0."""
    if LIGER_ERROR is not None or os.environ.get("BUDGIE_FLCE_LEAN", "1") != "1":
        return
    import triton
    from liger_kernel.ops import fused_linear_cross_entropy as flce
    if getattr(flce.fused_linear_cross_entropy_forward, "_budgie_lean", False):
        return
    original, ce_kernel = flce.fused_linear_cross_entropy_forward, flce.liger_cross_entropy_kernel
    warps = 16 if flce.is_hip() else 32

    def forward(_input, weight, target, ce_weight=None, bias=None, ignore_index=-100, lse_square_scale=0.0,
                label_smoothing=0.0, reduction="mean", softcap=None, return_z_loss=False, accum_dtype=None,
                use_token_scaling=False, return_token_accuracy=False, return_predicted_tokens=False):
        if (ce_weight is not None or bias is not None or lse_square_scale != 0.0 or label_smoothing != 0.0
                or reduction not in ("sum", "none") or return_z_loss or use_token_scaling or return_token_accuracy
                or return_predicted_tokens or accum_dtype != torch.float32 or not _input.is_cuda
                or not flce._ADDMM_SUPPORTS_OUT_DTYPE or _input.dtype not in (torch.float16, torch.bfloat16)
                or weight.dtype != _input.dtype):
            return original(_input, weight, target, ce_weight=ce_weight, bias=bias, ignore_index=ignore_index,
                            lse_square_scale=lse_square_scale, label_smoothing=label_smoothing, reduction=reduction,
                            softcap=softcap, return_z_loss=return_z_loss, accum_dtype=accum_dtype,
                            use_token_scaling=use_token_scaling, return_token_accuracy=return_token_accuracy,
                            return_predicted_tokens=return_predicted_tokens)
        BT, H = _input.shape
        V = weight.shape[0]
        block = min(flce.MAX_FUSED_SIZE, triton.next_power_of_2(V))
        inc_factor = triton.cdiv(V, H)                                   # Liger's chunking, unchanged
        chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
        needs_grad = _input.requires_grad
        grad_input = torch.empty_like(_input) if needs_grad else torch.zeros_like(_input)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if needs_grad and weight.requires_grad else None
        loss_1d = torch.zeros(BT, dtype=torch.float32, device=_input.device)
        target = target.contiguous()
        for start in range(0, BT, chunk_size):
            end = min(start + chunk_size, BT)
            x = _input[start:end]
            logits = (x @ weight.t()).contiguous()                       # becomes d loss / d logits in place
            loss_slice = loss_1d[start:end]
            ce_kernel[(end - start,)](
                X_ptr=logits, X_stride=logits.stride(-2), Y_ptr=target[start:end], Y_stride=1, weight_ptr=None,
                loss_ptr=loss_slice, z_loss_ptr=None, loss_stride=1, token_accuracy_ptr=None, token_accuracy_stride=0,
                predicted_tokens_ptr=None, predicted_tokens_stride=0, n_cols=V, n_non_ignore=1,
                sum_non_ignore_weight=1, weight_sum=0.0, ignore_index=ignore_index, lse_square_scale=0.0,
                label_smoothing=0.0, reduction=reduction, softcap=softcap, RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False, RETURN_PREDICTED_TOKENS=False, HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None, HAS_GRADIENTS=needs_grad, BLOCK_SIZE=block, num_warps=warps)
            if needs_grad:
                torch.mm(logits, weight, out=grad_input[start:end])
                if grad_weight is not None:
                    torch.addmm(grad_weight, logits.t(), x, out_dtype=torch.float32, out=grad_weight)
        loss = loss_1d if reduction == "none" else torch.sum(loss_1d)
        grad_weight = grad_weight.to(weight.dtype) if grad_weight is not None else None
        return loss, None, None, None, grad_input, grad_weight, None

    forward._budgie_lean = True
    flce.fused_linear_cross_entropy_forward = forward


_patch_liger_flce_forward()


try:
    from xformers.ops import fmha
    from xformers.ops.fmha import attn_bias as _xbias
    from xformers.ops.fmha import cutlass as _cutlass
    XFORMERS_ERROR = None
except Exception as e:
    XFORMERS_ERROR = f"{type(e).__name__}: {e}"

try:
    from flash_attn.flash_attn_interface import _flash_attn_backward, _flash_attn_forward
    FLASH_ERROR = None
except Exception as e:
    FLASH_ERROR = f"{type(e).__name__}: {e}"

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_VARLEN_ERROR = None
except Exception as e:
    FLASH_VARLEN_ERROR = f"{type(e).__name__}: {e}"

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gated_delta_rule
    FLA_ERROR = None
except Exception as e:
    FLA_ERROR = f"{type(e).__name__}: {e}"

try:
    from torch.nn.attention.flex_attention import BlockMask as _BlockMask, flex_attention as _flex_attention  # noqa: F401
    FLEX_ERROR = None
except Exception as e:
    FLEX_ERROR = f"{type(e).__name__}: {e}"

GROUPS = {"liger": ("rms_norm", "rope", "loss", "embedding"), "xformers": ("attention",), "flash_attn": ("flash",),
          "fla": ("gated_delta",), "flex": ("sparse_flex", "vision_flex")}
FLAGS = {name: False for names in GROUPS.values() for name in names}
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
IGNORE = -100


def _error(name):
    """Why the package behind kernel `name` did not import, or None."""
    return {"attention": XFORMERS_ERROR, "flash": FLASH_ERROR, "gated_delta": FLA_ERROR,
            "sparse_flex": FLEX_ERROR, "vision_flex": FLEX_ERROR}.get(name, LIGER_ERROR)


def available(name):
    """Whether the package behind kernel `name` imported."""
    return _error(name) is None


def configure(**switches):
    """Set kernels on or off: `liger=True`, `xformers=True`, or a kernel by name (`rms_norm`, `rope`, `loss`,
    `embedding`, `attention`). A kernel whose package is not usable stays off, with a warning. Returns the active kernels."""
    for key, on in switches.items():
        if key not in GROUPS and key not in FLAGS:
            raise ValueError(f"unknown kernel {key!r}; expected one of {sorted(GROUPS) + sorted(FLAGS)}")
        for name in GROUPS.get(key, (key,)):
            if on and not available(name):
                logger.warning(f"{name} kernel not enabled: {_error(name)}")
                on = False
            FLAGS[name] = bool(on)
    return active()


def active():
    return [name for name, on in FLAGS.items() if on]


def describe():
    on = active()
    return ("Liger " + ", ".join(n for n in GROUPS["liger"] if n in on) if any(n in on for n in GROUPS["liger"]) else "Liger off") + \
           "; " + ("xformers attention" if "attention" in on else "xformers off") + \
           "; " + ("FlashAttention" if "flash" in on else "FlashAttention off") + \
           (" (+ vision tower varlen)" if "flash" in on and "attention" not in on and FLASH_VARLEN_ERROR is None
            and VISION_FLASH[0] else "") + \
           "; " + ("fla Gated DeltaNet" if "gated_delta" in on else "fla off") + \
           "; " + ("FlexAttention sparse global" if "sparse_flex" in on else "FlexAttention off") + \
           ("; FlexAttention vision sparse global" if "vision_flex" in on else "")


def use(name, x):
    """Whether kernel `name` handles tensor x (CUDA, a dtype the kernels take)."""
    return FLAGS[name] and x.is_cuda and x.dtype in _DTYPES


def _from_environment():
    tokens = [t.strip() for t in os.environ.get("BUDGIE_KERNELS", "").split(",") if t.strip()]
    if tokens:
        configure(**{t: True for t in tokens})


# --------------------------------------------------------------------------- RMSNorm

if LIGER_ERROR is None:
    _LLAMA = _str_to_casting_mode["llama"]

    @torch.library.custom_op("budgie::liger_rms_norm", mutates_args=())
    def _liger_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """x [..., d] -> (x / rms(x) * weight in x's dtype, the fp32 inverse rms of every row)."""
        y, _, rstd, _, _, _ = rms_norm_forward(x.contiguous(), weight, eps, 0.0, "llama", None)
        return y, rstd

    @_liger_rms_norm.register_fake
    def _(x, weight, eps):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device), x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)

    @torch.library.custom_op("budgie::liger_rms_norm_backward", mutates_args=())
    def _liger_rms_norm_backward(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = x.shape[-1]
        block, warps = calculate_settings(d)
        # in_place=False: dy may be the same tensor the residual branch receives
        dx, dw = rms_norm_backward(dy.contiguous().view(-1, d), x.contiguous().view(-1, d), weight, rstd, 0.0, _LLAMA, block, warps, False, None)
        return dx.view(x.shape), dw

    @_liger_rms_norm_backward.register_fake
    def _(dy, x, weight, rstd):
        return torch.empty(x.shape, dtype=dy.dtype, device=x.device), torch.empty_like(weight)

    def _rms_setup(ctx, inputs, output):
        x, weight, _ = inputs
        ctx.save_for_backward(x, weight, output[1])

    def _rms_backward(ctx, dy, _drstd):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _liger_rms_norm_backward(dy, x, weight, rstd)
        return dx, dw, None

    _liger_rms_norm.register_autograd(_rms_backward, setup_context=_rms_setup)


def rms_norm(x, weight, eps):
    """x / rms(x) * weight, in x's dtype (normalised in fp32 and rounded once, after the scale)."""
    return _liger_rms_norm(x, weight, eps)[0]


# --------------------------------------------------------------------------- RoPE

if LIGER_ERROR is None:
    @torch.library.custom_op("budgie::liger_rope", mutates_args=())
    def _liger_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool) -> torch.Tensor:
        """x [B, T, H, D] -> a rotated copy (inverse: rotated the other way, which is the gradient). cos, sin
        [B or 1, T, D], fp32. Liger's kernel works in place, hence the copy."""
        out = x.clone(memory_format=torch.contiguous_format)
        dummy = out.new_zeros(out.shape[0], out.shape[1], 1, out.shape[3])   # the kernel always rotates a key tensor too
        rotate = rope_backward if inverse else rope_forward
        rotated = rotate(out.transpose(1, 2), dummy.transpose(1, 2), cos, sin)[0]
        return rotated.transpose(1, 2).contiguous()

    @_liger_rope.register_fake
    def _(x, cos, sin, inverse):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    def _rope_setup(ctx, inputs, output):
        _, cos, sin, inverse = inputs
        ctx.save_for_backward(cos, sin)
        ctx.inverse = inverse

    def _rope_backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        return _liger_rope(dy, cos, sin, not ctx.inverse), None, None, None

    _liger_rope.register_autograd(_rope_backward, setup_context=_rope_setup)


def rope(x, cos, sin):
    """Rotary embedding of x [B, H, T, D] by cos, sin [B or 1, T, D] (half-split convention, fp32 maths): the same
    function as RotaryEmbedding.apply, returned in x's dtype."""
    return _liger_rope(x.transpose(1, 2), cos, sin, False).transpose(1, 2)


def rope_packed(x, cos, sin):
    """The same for packed tokens: x [T, H, D], cos, sin [T, D] fp32 (the vision tower's 2-D angles)."""
    return _liger_rope(x[None], cos.float()[None], sin.float()[None], False)[0]


# --------------------------------------------------------------------------- loss

@functools.lru_cache(maxsize=None)
def _fused_loss_module(softcap, reduction):
    # fp32 accumulation of the weight gradient across Liger's token chunks. With "sum" the gradients it precomputes in
    # the logits' dtype are (p - onehot), of order 1, and the loss scale / token count come after, in backward
    return LigerFusedLinearCrossEntropyLoss(ignore_index=IGNORE, reduction=reduction, softcap=softcap, accum_dtype=torch.float32)


def linear_cross_entropy(h, weight, target, softcap, reduction="sum"):
    """Cross entropy of softcap-ed (h @ weight.T) against `target`, in fp32, without materialising the logits.
    h [N, d]; weight [V, d]; target [N], IGNORE rows count 0. "sum": the scalar sum over rows (the training loss);
    "none": the [N] per-row values (evaluation, no gradient)."""
    return _fused_loss_module(softcap or None, reduction)(weight, h, target)


# --------------------------------------------------------------------------- embedding

def embedding(ids, weight):
    """weight[ids] by Liger's embedding kernel. Its backward adds each row's gradient into a zeroed copy of the table
    (in the table's dtype) with atomics, so, unlike F.embedding's sorted fp32 accumulation, it is not deterministic."""
    return LigerEmbeddingFunction.apply(weight, ids)


# --------------------------------------------------------------------------- attention

@functools.lru_cache(maxsize=256)
def _window_bias(batch, length, window, device):
    """Causal attention over `batch` sequences of `length` tokens laid end to end, each token seeing itself and the
    window - 1 before it (token i sees keys i - window + 1 .. i of its own sequence). CUTLASS supports this mask
    in backward as well as forward."""
    return _xbias.BlockDiagonalCausalMask.from_seqlens([length] * batch, device=device).make_local_attention(window)


def _bias(q, k, window, mask_type):
    """The xformers bias for a call of window attention, and whether the batch is folded into one long sequence."""
    if window is not None:
        if mask_type != 1:
            raise NotImplementedError("a sliding window with a bottom-right-aligned mask")
        return _window_bias(q.shape[0], q.shape[1], int(window), q.device), True
    return (_xbias.LowerTriangularMask() if mask_type == 1 else _xbias.LowerTriangularFromBottomRightMask()), False


def attention_forward(q, k, v, scale, window, mask_type):
    """Causal attention from xformers' CUTLASS kernel. q [B, Tq, H, D], k, v [B, Tk, H, D]; mask_type 1: top-left
    causal (Tq == Tk), 2: bottom-right (the queries are the last Tq keys); window: keys per query or None.
    Returns (output [B, Tq, H, D], log-sum-exp [B, H, Tq] fp32)."""
    bias, fold = _bias(q, k, window, mask_type)
    B, Tq = q.shape[:2]
    if fold:
        q, k, v = (t.reshape(1, -1, *t.shape[2:]) for t in (q, k, v))
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(q, k, v, attn_bias=bias, scale=scale, op=_cutlass.FwOp)
    return out.reshape(B, Tq, *out.shape[2:]), lse[:, :, :Tq]


def attention_backward(grad, q, k, v, out, lse, scale, window, mask_type):
    """Gradients (dq, dk, dv) of attention_forward given the output `out` and log-sum-exp `lse` [B, H, Tq] it
    was differentiated at (the caller may change both together, as sdpa.py does to add the sink)."""
    bias, fold = _bias(q, k, window, mask_type)
    shapes = q.shape, k.shape, v.shape
    pad = (-lse.shape[-1]) % 32                                  # the kernel keeps it padded to a multiple of 32
    lse = (F.pad(lse, (0, pad)) if pad else lse).contiguous()    # (F.pad copies even when there is nothing to pad)
    if fold:
        grad, q, k, v, out = (t.reshape(1, -1, *t.shape[2:]) for t in (grad, q, k, v, out))
    grads = fmha.memory_efficient_attention_backward(grad, out, lse, q, k, v, attn_bias=bias, scale=scale, op=_cutlass.BwOp)
    return tuple(g.reshape(s) for g, s in zip(grads, shapes))


def flash_supported(q):
    """Whether flash_forward can take q [B, Tq, H, D]: CUDA, fp16 / bf16, head_dim a multiple of 8 up to 256."""
    return FLAGS["flash"] and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] % 8 == 0 and q.shape[-1] <= 256


def flash_forward(q, k, v, scale, window, mask_type):
    """Causal attention from FlashAttention 2, same contract as attention_forward. Its causal mask is aligned to the
    bottom right, which is mask_type 2 and, with Tq == Tk, also mask_type 1; the window is its own window_size_left
    (token i sees keys i - window + 1 .. i). Returns (output [B, Tq, H, D], log-sum-exp [B, H, Tq] fp32)."""
    out, lse, _, _ = _flash_attn_forward(q, k, v, 0.0, scale, True, -1 if window is None else int(window) - 1, 0, 0.0, None, False)
    return out, lse


def flash_backward(grad, q, k, v, out, lse, scale, window, mask_type):
    """Gradients (dq, dk, dv) of flash_forward given `out` and `lse` (the caller may change both together, as sdpa.py
    does to add the sink: FlashAttention's backward rebuilds the probabilities as exp(score - lse))."""
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(grad, q, k, v, out, lse.contiguous(), dq, dk, dv, 0.0, scale, True,
                         -1 if window is None else int(window) - 1, 0, 0.0, None, False, None)
    return dq, dk, dv


@functools.lru_cache(maxsize=32)
def _block_bias(seqlens, device):
    return _xbias.BlockDiagonalMask.from_seqlens(list(seqlens), device=device)


VISION_FLASH = [True]       # False once the start-up check finds the varlen path wrong: the text model keeps "flash"


@functools.lru_cache(maxsize=64)
def _cu_seqlens(seqlens, device):
    out = torch.zeros(len(seqlens) + 1, dtype=torch.int32)
    out[1:] = torch.tensor(seqlens, dtype=torch.int32).cumsum(0)
    return out.to(device)


def use_blocks(x):
    """Whether block_attention can run for tensors like x: xformers ("attention"), or else FlashAttention's
    variable-length kernel ("flash", 2026-12-01: the PC's 5070 Ti has no xformers; flash-attn is built for it)."""
    return use("attention", x) or (use("flash", x) and FLASH_VARLEN_ERROR is None and VISION_FLASH[0])


def block_attention(q, k, v, seqlens, scale):
    """Full (bidirectional) attention inside each block of consecutive tokens, q, k, v [T, H, D] packed with no
    padding, `seqlens` the blocks' lengths in order (summing to T, none zero): one xformers call with a
    block-diagonal mask, or (no xformers, kernel "flash" on) one flash_attn_varlen_func call with the blocks as its
    sequences (fp16 / bf16 only: fp32 inputs run in bf16). Returns [T, H, D] in q's dtype."""
    seqlens = tuple(int(n) for n in seqlens)
    if FLAGS["attention"]:
        bias = _block_bias(seqlens, q.device)
        return fmha.memory_efficient_attention(q[None], k[None], v[None], attn_bias=bias, scale=scale)[0]
    cd = q.dtype
    half = cd if cd in (torch.float16, torch.bfloat16) else torch.bfloat16
    cu = _cu_seqlens(seqlens, q.device)
    n = max(seqlens)
    out = flash_attn_varlen_func(q.to(half), k.to(half), v.to(half), cu, cu, n, n, softmax_scale=scale, causal=False)
    return out.to(cd)


# --------------------------------------------------------------------------- start-up check

def _close(a, b, tol):
    return (a.float() - b.float()).abs().max().item() <= tol * max(1.0, b.float().abs().max().item())


def self_check(device):
    """Run each enabled kernel, forward and backward, on small tensors on `device` against its PyTorch
    equivalent. A kernel that raises or disagrees is switched off, with a warning. Returns {kernel: "ok" or why not}."""
    report = {}
    for name in active():
        try:
            with torch.random.fork_rng(devices=[device]):   # the caller's random state is left as it was
                torch.manual_seed(0)
                bad = _CHECKS[name](device)
        except Exception as e:  # a kernel this GPU / triton cannot run raises anything
            bad = f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
        report[name] = bad or "ok"
        if bad:
            logger.warning(f"{name} kernel switched off: {bad}")
            FLAGS[name] = False
    return report


def _check_rms_norm(device):
    for x_dtype in (torch.float16, torch.float32):         # fp32: the residual stream, with fp16 weights
        x = torch.randn(3, 37, 256, device=device, dtype=x_dtype).requires_grad_()
        w = (1 + 0.1 * torch.randn(256, device=device, dtype=torch.float16)).requires_grad_()
        xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
        xn = xr.float() * torch.rsqrt(xr.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        ref = wr * xn.to(wr.dtype)
        got = rms_norm(x, w, 1e-5).to(w.dtype)
        g = torch.randn_like(ref)
        ref.backward(g), got.backward(g)
        for label, a, b in (("y", got, ref), ("dx", x.grad, xr.grad), ("dw", w.grad, wr.grad)):
            if not _close(a, b, 2e-2):
                return f"rms_norm {label} differs from PyTorch (x {x_dtype})"


def _check_rope(device):
    B, H, T, D = 2, 3, 41, 64
    x = torch.randn(B, T, H, D, device=device, dtype=torch.float16).transpose(1, 2).requires_grad_()
    freqs = torch.arange(T, device=device, dtype=torch.float32)[None, :, None] * torch.rand(D // 2, device=device)[None, None]
    cos, sin = torch.cat([freqs, freqs], -1).cos(), torch.cat([freqs, freqs], -1).sin()
    before = x.detach().clone()
    xr = x.detach().clone().requires_grad_()
    half = D // 2
    xf = xr.float()
    ref = (xf * cos[:, None] + torch.cat([-xf[..., half:], xf[..., :half]], -1) * sin[:, None]).to(torch.float16)
    got = rope(x, cos, sin)
    g = torch.randn_like(ref)
    ref.backward(g), got.backward(g)
    if not torch.equal(x.detach(), before):
        return "rope rotated its input in place"
    if not _close(got, ref, 2e-3):
        return "rope output differs from PyTorch"
    if not _close(x.grad, xr.grad, 5e-3):
        return "rope gradient differs from PyTorch"
    from .vision import apply_rotary, rotary_angles     # the vision tower's packed 2-D form
    n = 97
    rows, cols = torch.randint(0, 40, (n,), device=device), torch.randint(0, 60, (n,), device=device)
    cos, sin = (c.float() for c in rotary_angles(rows, cols, 128, 10000.0))
    x = torch.randn(n, 8, 128, device=device, dtype=torch.float16).requires_grad_()
    xr = x.detach().clone().requires_grad_()
    ref, got = apply_rotary(xr, cos[:, None], sin[:, None]), rope_packed(x, cos, sin)
    g = torch.randn_like(ref)
    ref.backward(g), got.backward(g)
    if not _close(got, ref, 2e-3) or not _close(x.grad, xr.grad, 5e-3):
        return "rope differs from PyTorch on the vision tower's packed 2-D rotary"


def _check_loss(device):
    N, d, V, cap = 300, 128, 500, 50.0
    h = torch.randn(N, d, device=device, dtype=torch.float16).requires_grad_()
    w = (0.2 * torch.randn(V, d, device=device, dtype=torch.float16)).requires_grad_()
    target = torch.randint(0, V, (N,), device=device)
    target[::7] = IGNORE
    hr, wr = h.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    logits = cap * torch.tanh((hr @ wr.t()).float() / cap)
    keep = target != IGNORE
    ref = F.cross_entropy(logits[keep], target[keep], reduction="sum")
    got = linear_cross_entropy(h, w, target, cap)
    (ref * 4.0).backward(), (got * 4.0).backward()
    if not _close(got, ref, 2e-3):
        return f"fused loss {got.item():.5f} differs from PyTorch {ref.item():.5f}"
    for label, a, b in (("dh", h.grad, hr.grad), ("dw", w.grad, wr.grad)):
        if not _close(a, b, 1e-2):
            return f"fused loss {label} differs from PyTorch"
    with torch.no_grad():
        per_token = linear_cross_entropy(h.detach(), w.detach(), target, cap, "none")
    if not _close(per_token[keep], F.cross_entropy(logits[keep].detach(), target[keep], reduction="none"), 2e-3) or per_token[~keep].abs().max() != 0:
        return "per-token fused cross entropy differs from PyTorch"
    if not torch.allclose(per_token.sum(), got.detach(), rtol=1e-4):
        return "per-token values do not sum to the summed loss"


def _check_embedding(device):
    table = torch.randn(300, 96, device=device, dtype=torch.float16).requires_grad_()
    ref_table = table.detach().clone().requires_grad_()
    ids = (torch.rand(4, 50, device=device) ** 3 * 300).long().clamp_max(299)      # skewed: some rows repeat many times
    g = torch.randn(4, 50, 96, device=device, dtype=torch.float16)
    got, ref = embedding(ids, table), F.embedding(ids, ref_table)
    got.backward(g), ref.backward(g)
    if not torch.equal(got, ref):
        return "embedding lookup differs from F.embedding"
    if not _close(table.grad, ref_table.grad, 1e-2):
        return "embedding gradient differs from F.embedding"


def _check_attention(device):
    from .sdpa import sdpa_window                     # circular at import time, fine here
    B, H, T, D, W = 2, 4, 200, 64, 48
    sinks = torch.randn(H, device=device)
    for window, tail in ((None, False), (W, False), (None, True)):
        q, k, v = (torch.randn(B, H, T, D, device=device, dtype=torch.float16, requires_grad=True) for _ in range(3))
        g = torch.randn(B, H, T, D, device=device, dtype=torch.float16)
        results = {}
        for backend in (False, True):
            FLAGS["attention"] = backend
            qq, kk, vv, ss = (t.detach().clone().requires_grad_() for t in (q, k, v, sinks))
            out = sdpa_window(qq, kk, vv, D ** -0.5, ss, window, tail=tail)
            out.backward(g)
            results[backend] = (out, qq.grad, kk.grad, vv.grad, ss.grad)
        FLAGS["attention"] = True
        for label, a, b in zip(("output", "dq", "dk", "dv", "dsink"), results[True], results[False]):
            if not _close(a, b, 1e-2):
                return f"xformers attention {label} differs from the aten kernel (window {window}, tail {tail})"
    return _check_vision_attention(device)


def _check_vision_attention(device, flag="attention"):
    """The vision tower's window and dense global attention, with block_attention (on `flag`'s kernel: "attention" =
    xformers, "flash" = FlashAttention varlen with xformers off) and with SDPA: images of mixed sizes, every patch
    kept and a random quarter kept (MAE), head_dim 128 as in the tower."""
    saved_xformers = FLAGS["attention"]
    if flag == "flash":
        FLAGS["attention"] = False
    try:
        return _compare_vision_attention(device, flag)
    finally:
        FLAGS["attention"] = saved_xformers
        FLAGS[flag] = True


def _compare_vision_attention(device, flag):
    from .vision import Layout, global_attention, window_attention
    shapes = torch.tensor([[6, 20], [4, 4], [6, 20], [17, 5]])
    total = int((shapes[:, 0] * shapes[:, 1]).sum())
    spec = {"dense_max_patches": 1 << 30}
    for keep in (None, torch.rand(total) < 0.25):
        layout = Layout(shapes, 4, device, keep)
        q, k, v = (torch.randn(layout.n, 8, 128, device=device, dtype=torch.float16) for _ in range(3))
        g = torch.randn_like(q)
        for name, fn in (("window", lambda *t: window_attention(*t, layout)),
                         ("global", lambda *t: global_attention(*t, t[1], layout, spec, None))):
            results = {}
            for backend in (False, True):
                FLAGS[flag] = backend
                qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
                out = fn(qq, kk, vv)
                out.backward(g)
                results[backend] = (out, qq.grad, kk.grad, vv.grad)
            FLAGS[flag] = True
            for label, a, b in zip(("output", "dq", "dk", "dv"), results[True], results[False]):
                if not _close(a, b, 1e-2):
                    return (f"{'xformers' if flag == 'attention' else 'FlashAttention varlen'} vision {name} attention "
                            f"{label} differs from SDPA (keep {keep is not None})")


def _check_flash(device):
    """FlashAttention against the aten memory-efficient kernel through sdpa_window, in bf16, for every mask the model
    uses: plain causal, a sliding window, and the bottom-right-aligned chunk (tail)."""
    from .sdpa import sdpa_window
    B, H, T, D, W = 2, 4, 200, 128, 48
    sinks = torch.randn(H, device=device)
    saved = FLAGS["attention"]
    FLAGS["attention"] = False
    try:
        for window, tail, Tq in ((None, False, T), (W, False, T), (None, True, 72)):
            q = torch.randn(B, H, Tq, D, device=device, dtype=torch.bfloat16)
            k, v = (torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16) for _ in range(2))
            g = torch.randn(B, H, Tq, D, device=device, dtype=torch.bfloat16)
            results = {}
            for backend in (False, True):
                FLAGS["flash"] = backend
                qq, kk, vv, ss = (t.detach().clone().requires_grad_() for t in (q, k, v, sinks))
                out = sdpa_window(qq, kk, vv, D ** -0.5, ss, window, tail=tail)
                out.backward(g)
                results[backend] = (out, qq.grad, kk.grad, vv.grad, ss.grad)
            FLAGS["flash"] = True
            for label, a, b in zip(("output", "dq", "dk", "dv", "dsink"), results[True], results[False]):
                if not _close(a, b, 2e-2):
                    return f"FlashAttention {label} differs from the aten kernel (window {window}, tail {tail})"
    finally:
        FLAGS["attention"] = saved
    if not FLAGS["attention"] and FLASH_VARLEN_ERROR is None:   # the tower's packed attention runs on it (block_attention)
        try:
            bad = _check_vision_attention(device, flag="flash")
        except Exception as e:
            bad = f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
        if bad:                                  # only the tower's use goes; the text model's window attention keeps it
            VISION_FLASH[0] = False
            logger.warning(f"FlashAttention varlen for the vision tower switched off: {bad}")


def _check_gated_delta(device):
    """fla's Gated DeltaNet (through retention.gated_delta_fla) against the fp64 token-by-token reference, forward
    and backward: the branch's head size (128), fp32 inputs as the branch passes them, a length that is not a multiple
    of fla's chunk, documents starting mid-row and at the first token, and a carried-in state."""
    from .retention import document_positions, gated_delta_fla, gated_delta_reference
    B, T, H, D = 2, 150, 2, 128
    q, k = (F.normalize(torch.randn(B, T, H, D, device=device), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, D, device=device)
    lam = torch.rand(B, T, H, device=device) * 0.3 + 1e-3
    beta = torch.rand(B, T, H, device=device)
    S0 = 0.1 * torch.randn(B, H, D, D, device=device)
    is_bos = torch.zeros(B, T, dtype=torch.bool, device=device)
    is_bos[0, [0, 40, 41, 97]] = True                  # row 0: carried-in state discarded, a one-token document
    is_bos[1, [70]] = True                             # row 1: the carried-in state is used
    dp = document_positions(is_bos)
    go, gS = torch.randn(B, T, H, D, device=device), torch.randn(B, H, D, D, device=device)
    results = []
    for fn, dt in ((gated_delta_fla, torch.float32), (gated_delta_reference, torch.float64)):
        leaves = [t.detach().to(dt).requires_grad_() for t in (q, k, v, lam, beta, S0)]
        o, S = fn(*leaves[:5], dp, leaves[5])
        ((o * go.to(dt)).sum() + (S * gS.to(dt)).sum()).backward()
        results.append((o, S, *(t.grad for t in leaves)))
    for label, a, b in zip(("output", "state", "dq", "dk", "dv", "dlam", "dbeta", "dS0"), *results):
        if not _close(a, b, 1e-2):
            return f"fla Gated DeltaNet {label} differs from the reference"


_FLEX_SMALL_TILES = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}


def _check_sparse_flex(device):
    """The FlexAttention path of sparse.py against its PyTorch path, forward and backward (q, k, v, the pooling score,
    the sinks): a small spec where selection, pooled tiles and padding queries all matter, in fp32, and the model's spec
    at 2,048 tokens with head_dim 128 in bf16 (the training case). If the fused kernel does not fit this GPU's shared
    memory with FlexAttention's default tiles, it is tried once more with smaller ones, which are then kept."""
    from . import sparse
    try:
        return _compare_sparse_flex(device)
    except Exception as e:
        text = str(e).lower()
        if sparse.FLEX_KERNEL_OPTIONS is not None or not any(s in text for s in ("out of resource", "shared memory", "no valid triton")):
            raise
        sparse.FLEX_KERNEL_OPTIONS = dict(_FLEX_SMALL_TILES)
        logger.warning(f"FlexAttention: default tiles do not fit this GPU ({str(e).splitlines()[0][:120]}); trying {_FLEX_SMALL_TILES}")
        return _compare_sparse_flex(device)


def _compare_sparse_flex(device):
    from .configuration_budgie import DEFAULT_SPARSE_GLOBAL
    from .sparse import compress_kv, sparse_attention
    small = {"every": 1, "compress": 16, "select": 2, "group": 4, "local": 16}
    for spec, (B, H, Hkv, T, D), dtype, tol in ((small, (2, 4, 2, 300, 64), torch.float32, 1e-2),
                                                (DEFAULT_SPARSE_GLOBAL, (1, 4, 2, 2048, 128), torch.bfloat16, 3e-2)):
        q = torch.randn(B, H, T, D, device=device, dtype=dtype)
        k, v = (torch.randn(B, Hkv, T, D, device=device, dtype=dtype) for _ in range(2))
        u = 0.3 * torch.randn(Hkv, D, device=device)
        sinks = torch.randn(H, device=device)
        g = torch.randn(B, H, T, D, device=device, dtype=dtype)
        results = {}
        for backend in (False, True):
            FLAGS["sparse_flex"] = backend
            leaves = [t.detach().clone().requires_grad_() for t in (q, k, v, u, sinks)]
            kc, vc, blk_ok = compress_kv(leaves[1], leaves[2], leaves[3], spec["compress"])
            out, _ = sparse_attention(leaves[0], leaves[1], leaves[2], kc, vc, blk_ok, p0=0, spec=spec, sinks=leaves[4],
                                      scale=D ** -0.5)
            (out.float() * g.float()).sum().backward()
            results[backend] = (out, *(t.grad for t in leaves))
        FLAGS["sparse_flex"] = True
        for label, a, b in zip(("output", "dq", "dk", "dv", "dpool", "dsink"), results[True], results[False]):
            if not _close(a, b, tol):
                return f"FlexAttention sparse {label} differs from the PyTorch path ({dtype}, T {T})"


def _check_vision_flex(device):
    """The vision tower's FlexAttention path (flex_sparse_attention_2d) against sparse_attention_2d, forward and backward
    (q, k, v, the pre-rotary keys, the pooling score): odd-sized images (padding windows, partial blocks) with a small
    selection in fp32, and the tower's spec at 64 x 72 patches, head_dim 128, in bf16 (the training case). Uses the
    tiles the text model's check settled on; if the default tiles do not fit, smaller ones (kept for both)."""
    from . import sparse
    try:
        return _compare_vision_flex(device)
    except Exception as e:
        text = str(e).lower()
        if sparse.FLEX_KERNEL_OPTIONS is not None or not any(s in text for s in ("out of resource", "shared memory", "no valid triton")):
            raise
        sparse.FLEX_KERNEL_OPTIONS = dict(_FLEX_SMALL_TILES)
        logger.warning(f"FlexAttention (vision): default tiles do not fit this GPU ({str(e).splitlines()[0][:120]}); trying {_FLEX_SMALL_TILES}")
        return _compare_vision_flex(device)


def _compare_vision_flex(device):
    from .configuration_budgie import DEFAULT_VISION_CONFIG
    from .vision import flex_sparse_attention_2d, sparse_attention_2d
    tower = DEFAULT_VISION_CONFIG["tower"]
    small = dict(tower, select=3)
    for spec, (h, w), H, D, dtype, tol in ((small, (38, 50), 2, 64, torch.float32, 1e-2),
                                           (tower, (64, 72), 8, 128, torch.bfloat16, 3e-2)):
        T = h * w
        q, k, v, kr = (torch.randn(T, H, D, device=device, dtype=dtype) for _ in range(4))
        u = 0.3 * torch.randn(H, D, device=device)
        g = torch.randn(T, H, D, device=device, dtype=dtype)
        results = []
        for fn in (flex_sparse_attention_2d, sparse_attention_2d):
            leaves = [t.detach().clone().requires_grad_() for t in (q, k, v, kr, u)]
            out = fn(*leaves[:4], h, w, spec, leaves[4])
            (out.float() * g.float()).sum().backward()
            results.append((out, *(t.grad for t in leaves)))
        for label, a, b in zip(("output", "dq", "dk", "dv", "dk_raw", "dpool"), *results):
            if not _close(a, b, tol):
                return f"FlexAttention vision sparse {label} differs from the PyTorch path ({dtype}, {h} x {w})"


_CHECKS = {"rms_norm": _check_rms_norm, "rope": _check_rope, "loss": _check_loss, "embedding": _check_embedding,
           "attention": _check_attention, "flash": _check_flash, "gated_delta": _check_gated_delta,
           "sparse_flex": _check_sparse_flex, "vision_flex": _check_vision_flex}

_from_environment()
