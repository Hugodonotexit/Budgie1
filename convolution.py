"""Depthwise causal convolution, with the causal-conv1d CUDA kernel when it is usable."""

import os

import torch.nn.functional as F
import torch
from torch import nn

from transformers.cache_utils import Cache
from transformers.utils import logging

try:
    from causal_conv1d import causal_conv1d_fn
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function, causal_conv1d_fwd_function
    _CAUSAL_CONV1D_ERROR = None
except Exception as e:  # not installed, or its compiled extension was built against another torch
    causal_conv1d_fn = None
    _CAUSAL_CONV1D_ERROR = f"{type(e).__name__}: {e}"

logger = logging.get_logger(__name__)
DOC_KERNEL = os.environ.get("BUDGIE_DOC_CONV_KERNEL", "1") != "0"   # document-masked rows through the kernel (seq_idx)
if causal_conv1d_fn is None:
    logger.warning(f"causal-conv1d is not usable ({_CAUSAL_CONV1D_ERROR}); using the PyTorch fallback")


def _kernel_layout(t):
    """The kernel takes channel-first or channel-last [B, D, L]; anything else is made contiguous."""
    return t if t.stride(2) == 1 or t.stride(1) == 1 else t.contiguous()


if causal_conv1d_fn is not None:
    # The kernel wrapped as one functional custom op with its own backward, so torch.compile treats
    # it as a single opaque node and fuses the code around it. Called directly, causal-conv1d's
    # autograd.Function writes into a strided `out=` buffer, which torch.compile cannot trace: every
    # conv was a graph break.
    @torch.library.custom_op("budgie::causal_conv1d", mutates_args=())
    def _kernel_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return causal_conv1d_fwd_function(_kernel_layout(x), weight, None, None, None, None, False)

    @_kernel_conv.register_fake
    def _(x, weight):
        return torch.empty_like(_kernel_layout(x))

    @torch.library.custom_op("budgie::causal_conv1d_backward", mutates_args=())
    def _kernel_conv_backward(x: torch.Tensor, weight: torch.Tensor, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx, dweight, _, _ = causal_conv1d_bwd_function(_kernel_layout(x), weight, None, _kernel_layout(dout),
                                                        None, None, None, None, False, False)
        return dx, dweight

    @_kernel_conv_backward.register_fake
    def _(x, weight, dout):
        return torch.empty_like(_kernel_layout(x)), torch.empty_like(weight)

    def _setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _backward(ctx, dout):
        x, weight = ctx.saved_tensors
        return _kernel_conv_backward(x, weight, dout)

    _kernel_conv.register_autograd(_backward, setup_context=_setup_context)

    # The same kernel with document boundaries (seq_idx [B, L] int32, the document index of each token): a tap never
    # reads across a document start. Needs the channel-last layout. Replaces the shifted-and-masked PyTorch path for
    # document-masked rows, which saved every shifted copy for backward (2.6 GiB of the 3-V100 run's activations,
    # 2026-11-29).
    @torch.library.custom_op("budgie::causal_conv1d_doc", mutates_args=())
    def _kernel_conv_doc(x: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor) -> torch.Tensor:
        return causal_conv1d_fwd_function(x, weight, None, seq_idx, None, None, False)

    @_kernel_conv_doc.register_fake
    def _(x, weight, seq_idx):
        return torch.empty_like(x)

    @torch.library.custom_op("budgie::causal_conv1d_doc_backward", mutates_args=())
    def _kernel_conv_doc_backward(x: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor,
                                  dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if dout.stride(1) != 1:                       # the kernel wants dout channel-last too
            dout = dout.transpose(1, 2).contiguous().transpose(1, 2)
        dx, dweight, _, _ = causal_conv1d_bwd_function(x, weight, None, dout, seq_idx, None, None, None, False, False)
        return dx, dweight

    @_kernel_conv_doc_backward.register_fake
    def _(x, weight, seq_idx, dout):
        return torch.empty_like(x), torch.empty_like(weight)

    def _setup_context_doc(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _backward_doc(ctx, dout):
        x, weight, seq_idx = ctx.saved_tensors
        dx, dweight = _kernel_conv_doc_backward(x, weight, seq_idx, dout)
        return dx, dweight, None

    _kernel_conv_doc.register_autograd(_backward_doc, setup_context=_setup_context_doc)


def document_conv(x, weight, sample_pos):
    """Depthwise causal conv of x [B, T, D] (weight [D, W]) where no tap reaches back past the token's document start
    (sample_pos [B, T], 1 at each document's first token): the causal-conv1d kernel with seq_idx when usable, else
    None."""
    width = weight.shape[1]
    if causal_conv1d_fn is None or not x.is_cuda or not 2 <= width <= 4 or x.dtype != weight.dtype:
        return None
    seq_idx = (torch.cumsum((sample_pos == 1).to(torch.int32), dim=1, dtype=torch.int32) - 1).contiguous()
    xt = x.contiguous().transpose(1, 2)                # [B, D, T], channel-last
    return _kernel_conv_doc(xt, weight, seq_idx).transpose(1, 2)


def causal_conv(x, weight):
    """Depthwise causal conv: x [B, D, L], weight [D, W] -> [B, D, L], where
    out[t] = sum_j weight[:, j] * x[t - (W - 1) + j], so weight[:, -1] multiplies the current token
    and positions before the start count as zero. Same convention as causal-conv1d."""
    width = weight.shape[1]
    if causal_conv1d_fn is not None and x.is_cuda and 2 <= width <= 4 and x.dtype == weight.dtype:
        return _kernel_conv(x, weight)
    return F.conv1d(F.pad(x, (width - 1, 0)), weight[:, None, :], groups=x.shape[1])


def causal_conv_backend():
    """Which implementation `causal_conv` uses, for logging."""
    if causal_conv1d_fn is not None:
        return "causal-conv1d CUDA kernel"
    return f"PyTorch fallback (causal-conv1d unusable: {_CAUSAL_CONV1D_ERROR})"


class CausalConv(nn.Module):
    """Depthwise causal conv over the sequence axis, one filter per channel, no bias, no activation.
    Starts as the identity (only the current-token tap is 1).

    With a cache, its last (width - 1) inputs are kept in the layer's conv state `state_idx`, so
    decoding one token at a time gives exactly what the full-sequence forward gives."""

    def __init__(self, channels, width, layer_idx, state_idx):
        super().__init__()
        self.width, self.layer_idx, self.state_idx = width, layer_idx, state_idx
        self.weight = nn.Parameter(torch.zeros(channels, width))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.weight[:, -1] = 1.0

    def forward(self, x, cache: Cache | None = None, token_mask=None, sample_pos=None):
        """x: [B, T, D]. token_mask [B, T] zeroes padded positions first, so left padding sees
        the same zeros an unpadded sequence's start does. sample_pos [B, T] (documents.py, no cache): a tap
        that reaches back past the token's document start reads zero, as at the start of a sequence."""
        if token_mask is not None:
            x = x * token_mask[..., None].to(x.dtype)
        if sample_pos is not None:
            if cache is not None:
                raise ValueError("document masking (sample_pos) is for forwards without a cache")
            out = document_conv(x, self.weight, sample_pos) if DOC_KERNEL else None
            if out is not None:
                return out
            w = self.weight.to(x.dtype)
            out = x * w[:, -1]
            for back in range(1, self.width):         # x[t - back], where it is still in t's document
                shifted = torch.nn.functional.pad(x, (0, 0, back, 0))[:, :x.shape[1]]
                out = out + shifted * (sample_pos > back)[..., None].to(x.dtype) * w[:, -1 - back]
            return out
        xt = x.transpose(1, 2)  # [B, D, T], a channel-last view
        T = xt.shape[-1]
        if cache is not None:
            # Returns the cached last (width - 1) inputs followed by xt (zero-padded on the left
            # for a first call shorter than that), and stores the new tail.
            xt = cache.update_conv_state(xt, self.layer_idx, self.state_idx, conv_kernel_size=self.width - 1)
        out = causal_conv(xt, self.weight)
        # slice only when the cache made xt longer (2026-12-04): even the no-op [..., -T:] puts a SliceBackward in the
        # graph whose new zero gradient is channel-first, so the kernel's backward made it channel-last again: two
        # full-size copies per conv backward. Unsliced, dout arrives channel-last (the transpose of a [B, T, D] grad).
        return (out if out.shape[-1] == T else out[..., -T:]).transpose(1, 2)
