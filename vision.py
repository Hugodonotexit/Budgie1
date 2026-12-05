"""Image input: Budgie's own vision transformer (trained from scratch with the language model), a pixel shuffle and
an MLP projector into the residual stream.

Images keep their own aspect ratio and (within a token budget) their own resolution, as in Qwen3-VL / Qwen3.5: the
processor resizes each to a multiple of 32 px a side (patch 16 x pixel_shuffle 2), so one LM token covers 32 x 32 px.
The tower reads an image as a row-major list of 16 x 16 x 3 patches (`pixel_values` [images, max_patches, 768],
padded, with `pixel_attention_mask` [images, max_patches] and `spatial_shapes` [images, 2] = the patch grid (rows,
cols)). Inside the tower the patches of all images are packed into one [patches, width] sequence, so padding costs
nothing. Positions are 2-D rotary (half of each head's dimensions turn with the patch row, half with the column).

The patch embedding is a convolutional stem (ConvStem): separable stride-2 stages from the full-resolution image, so
each patch's vector also sees the pixels around it. Each layer is Budgie's: pre-RMSNorm, attention within the image
with QK-norm, and the deep FFN d -> w1 -> ... -> wn -> d (SiLU, centred dSiLU in the middle), with the text model's
convs made 2-D: Q, K/V and the FFN each read a `conv` x `conv` depthwise conv of their input over the image's patch
grid (not causal; zero at the image's edge), which also carries information across window edges. The 2-D convs run
on the causal-conv1d kernel (depthwise_conv2d). Attention is one of two kinds:

    windowed   every patch attends exactly to the patches of its `window` x `window` square (the grid is cut into
               aligned squares, the last row and column of squares padded); most layers.
    global     every `global_every`-th layer. An image of at most `dense_max_patches` patches gets plain full
               attention. A larger one gets compressed + selected attention, the 2-D, bidirectional form of sparse.py
               (NSA): the grid is cut into `compress` x `compress` blocks, and each block's queries (a query group)
               attend in ONE softmax over
                   compressed  every block of the image pooled into one key and value (sparse.compress_kv: a learned
                               softmax weighting, pool_score [heads, head_dim], 0 = the mean; pooled from the keys
                               before rotary, then rotated at the block's centre);
                   selected    the `select` blocks with the highest compressed attention summed over the group's
                               queries and all heads, every patch of them exactly; blocks of the group's own window
                               are not candidates;
                   local       the patches of the group's `window` x `window` square exactly.
               A screenshot at the 4096-token budget is 16384 patches: ~1024 + 256 + 256 keys per query instead of
               16384.

With the fused kernels on (kernels.py), the rotary runs on Liger's RoPE kernel and the window and dense global
attention on xformers: every window (or image) laid end to end with no padding, one call with a block-diagonal mask.

The pixel shuffle then concatenates each 2 x 2 square of neighbouring patch outputs into one vector, and the
projector LayerNorm -> Linear -> GELU -> Linear maps those to hidden_size. BudgieModel puts the result in place of the
<|image|> placeholders, in order.
"""

import functools

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .activations import CenteredDSiLU
from .configuration_budgie import BudgieConfig
from .convolution import causal_conv, causal_conv1d_fn
from .kernels import block_attention, rope_packed, use, use_blocks
from .norms import QKNorm, RMSNorm
from .rotary import RotaryEmbedding
from .sparse import BUDGET, NEG, _attend_groups, compress_kv


def rotary_angles(rows, cols, head_dim, theta, scaling=None):
    """(cos, sin) [n, head_dim] in fp64 for patches at (rows, cols) [n] (any float positions): the first half of
    each head's dimensions rotates with the row, the second with the column, each half-split as RotaryEmbedding.

    `scaling` (the tower's rope_extension; None = off) stretches both axes for bigger images than the tower was trained
    on, with the text model's RotaryEmbedding over each axis's head_dim / 2 dimensions: {"type": "linear", "factor":
    s} or {"type": "yarn", "factor": s, "original_max_position_embeddings": L, "beta_fast", "beta_slow"}, L in
    patches along one axis. cos and sin are multiplied by its attention factor (YaRN's 0.1 ln(s) + 1, or the optional
    "attention_factor"), so every attention logit is multiplied by its square."""
    quarter = head_dim // 4
    mscale = 1.0
    if scaling:
        base = {k: v for k, v in scaling.items() if k != "attention_factor"}
        inv, mscale = RotaryEmbedding(head_dim // 2, theta, base).inv_freq(rows.device)
        mscale = float(scaling.get("attention_factor", mscale))
    else:
        inv = 1.0 / theta ** (torch.arange(quarter, device=rows.device, dtype=torch.float64) / quarter)
    angles = torch.cat([rows.double()[:, None] * inv, cols.double()[:, None] * inv], dim=-1)
    angles = torch.cat([angles, angles], dim=-1)          # half-split: dimension j and j + head_dim/2 share an angle
    if mscale != 1.0:
        return angles.cos() * mscale, angles.sin() * mscale
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    """x [n, heads, head_dim] (or [batch, heads, n, head_dim] with cos/sin broadcast to it) rotated by (cos, sin)."""
    acc = torch.promote_types(x.dtype, torch.float32)
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x.to(acc) * cos.to(acc) + rotated.to(acc) * sin.to(acc)).to(x.dtype)


def rotate(x, cos, sin):
    """x [n, heads, head_dim] packed, rotated by (cos, sin) [n, head_dim]: Liger's RoPE kernel when it is on, else
    apply_rotary (fp32 maths either way, returned in x's dtype)."""
    if use("rope", x) and cos.dtype == torch.float32:
        return rope_packed(x, cos, sin)
    return apply_rotary(x, cos[:, None], sin[:, None])


def grid_squares(h, w, size, fill, offset=0, device=None):
    """The token indices of an h x w row-major grid (offset + r * w + c) cut into aligned size x size squares, the
    grid padded with `fill` to whole squares: [squares, size * size], squares row-major, tokens row-major inside."""
    H, W = -(-h // size) * size, -(-w // size) * size
    grid = torch.full((H, W), fill, dtype=torch.long, device=device)
    grid[:h, :w] = torch.arange(h * w, device=device).view(h, w) + offset
    return grid.view(H // size, size, W // size, size).permute(0, 2, 1, 3).reshape(-1, size * size)


class Layout:
    """Where every packed patch is: its row and column, which image it belongs to, and the windows.

    keep (optional, bool [all patches of all images], image after image, row-major) keeps only those patches in the
    packed sequence (masked image modelling): attention runs among the kept patches only, and the 2-D convs see the
    others as zeros (scattered into the full grid, convolved, gathered back), so a dropped patch never reaches a kept
    one. Windows hold each window's patches first (in grid order) and are cut to the fullest window's count."""

    def __init__(self, spatial_shapes, window, device, keep=None, dense_global=False):
        # Built on the host and copied over without waiting: index arithmetic on a few thousand ints, which as GPU
        # kernels cost one read back to the host each (.tolist(), nonzero, a max), every one of them draining the GPU's
        # queue. spatial_shapes / keep on the host cost no read back at all; on the GPU, one each.
        device = torch.device(device)
        self.dense_global = dense_global                # global layers: full attention whatever the size (see BudgieViT)
        if torch.is_tensor(spatial_shapes):
            spatial_shapes = spatial_shapes.tolist()
        self.shapes = [tuple(int(n) for n in hw) for hw in spatial_shapes]
        sizes = [h * w for h, w in self.shapes]
        self.offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        self.n = self.n_dense = sum(sizes)
        # runs of consecutive images of the same shape: (h, w, first image, images, first patch); each run's patches
        # are one contiguous [images, h, w, C] block, so convs and the stem take a run in one call
        self.runs = []
        for i, (hw, off) in enumerate(zip(self.shapes, self.offsets)):
            if self.runs and self.runs[-1][:2] == hw:
                h, w, first, count, start = self.runs[-1]
                self.runs[-1] = (h, w, first, count + 1, start)
            else:
                self.runs.append((*hw, i, 1, off))
        # rows, columns and windows built per run (a few ops per run, not per image)
        rows, cols, wins = [], [], []
        for h, w, _, count, start in self.runs:
            rows.append(torch.arange(h).repeat_interleave(w).repeat(count))
            cols.append(torch.arange(w).repeat(h).repeat(count))
            base = grid_squares(h, w, window, -1, 0)                             # [squares, window^2], pad = -1
            shift = start + torch.arange(count) * (h * w)
            wins.append(torch.where(base >= 0, base + shift[:, None, None], self.n).reshape(-1, base.shape[-1]))
        rows = torch.cat(rows) if rows else torch.zeros(0, dtype=torch.long)
        cols = torch.cat(cols) if cols else torch.zeros(0, dtype=torch.long)
        windows = torch.cat(wins) if wins else torch.zeros(0, window * window, dtype=torch.long)  # pad = n
        keep_idx = None
        counts = sizes
        if keep is not None:
            keep = keep.detach().to(device="cpu", dtype=torch.bool).reshape(-1)
            if keep.shape != (self.n_dense,):
                raise ValueError(f"keep must be [{self.n_dense}] (every patch of every image), got {tuple(keep.shape)}")
            self.keep_host = keep
            keep_idx = keep.nonzero().squeeze(1)
            self.n = len(keep_idx)
            remap = torch.full((self.n_dense + 1,), self.n, dtype=torch.long)
            remap[keep_idx] = torch.arange(self.n)
            windows = remap[windows]
            rows, cols = rows[keep_idx], cols[keep_idx]
            cs = F.pad(keep.long().cumsum(0), (1, 0))
            starts = torch.tensor(self.offsets, dtype=torch.long)
            counts = (cs[starts + torch.tensor(sizes, dtype=torch.long)] - cs[starts]).tolist()
        windows = windows.sort(-1).values                                   # real patches first, padding (= n) last
        windows = windows[:, :max(1, int((windows < self.n).sum(-1).max()))] if len(windows) else windows
        window_ok = windows < self.n
        self._host = (windows, window_ok)
        self.device = device
        self.rows, self.cols = _to_device(rows, device), _to_device(cols, device)
        self.windows, self.window_ok = _to_device(windows, device), _to_device(window_ok, device)
        self.keep_idx = None if keep_idx is None else _to_device(keep_idx, device)
        # each image's (h, w, first packed patch, packed patches); the same as shapes / offsets without keep
        self.spans = [(h, w, sum(counts[:i]), c) for i, ((h, w), c) in enumerate(zip(self.shapes, counts))]
        self._packing = None

    def window_packing(self):
        """(order, inverse, seqlens) for block_attention: order [n] the packed patches window by window (every patch
        is in exactly one window), inverse its inverse permutation, seqlens the windows' patch counts (empty windows
        left out). Built once per Layout, on the host, and shared by all its windowed layers."""
        if self._packing is None:
            windows, ok = self._host
            order = windows[ok]
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(len(order))
            seqlens = [c for c in ok.sum(-1).tolist() if c]
            self._packing = _to_device(order, self.device), _to_device(inverse, self.device), seqlens
        return self._packing


def _to_device(t, device):
    """A host tensor on `device` without waiting for the GPU: pinned (PyTorch's caching host allocator, which keeps the
    buffer until the copy has run), then a non-blocking copy."""
    if device.type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def _use_rows(x, k, channels):
    """Whether depthwise_conv2d takes the causal-conv1d row path for x (channels = channels per call)."""
    # the kernel call packs k*C channels into one sequence; causal-conv1d requires that divisible by 8
    # (the stem's first conv, directly on the 3-channel image, is not: C=3, k*C=9)
    return x.is_cuda and causal_conv1d_fn is not None and k <= 4 and (k * channels) % 8 == 0


def _conv2d(x, weight):
    """_conv_block's cuDNN / oneDNN path: one grouped conv2d."""
    n, H, W, C = x.shape
    m, k = weight.shape[0], weight.shape[-1]
    xc = x.permute(0, 3, 1, 2)
    xc = xc if m == 1 else xc.repeat(1, m, 1, 1)
    y = F.conv2d(xc, weight.reshape(m * C, 1, k, k), padding=k // 2, groups=m * C)    # [n, m*C, H, W]
    return y.permute(0, 2, 3, 1).reshape(n, H, W, m, C)


# Inductor's oneDNN conv lowering fails on dynamic shapes: on the CPU the conv stays out of compiled graphs (a
# compiled stem breaks its graph there); on a GPU Inductor hands it to cuDNN inside the graph
_conv2d_cpu = torch.compiler.disable(_conv2d)


def _conv_block(x, weight, rows: bool):
    """x [n, H, W, C] (channels last), weight [m, C, k, k] (m filters per channel, k odd) -> [n, H, W, m, C]: filter
    set j convolves every channel, zero outside each image. One kernel call for all m filter sets (see
    depthwise_conv2d). BudgieViT.compile_layers compiles it, so the copies around the kernel fuse."""
    n, H, W, C = x.shape
    m, k = weight.shape[0], weight.shape[-1]
    p = k // 2
    weight = weight.to(x.dtype)
    if not rows:
        return _conv2d(x, weight) if x.is_cuda else _conv2d_cpu(x, weight)
    seq = F.pad(x.reshape(n * H, W, C), (0, 0, 0, p)).repeat(1, 1, m * k)            # [n*H, W + p, m*k*C]
    w = weight.permute(0, 2, 1, 3).reshape(m * k * C, k)                              # channel (j*k + i)*C + c
    y = causal_conv(seq.transpose(1, 2), w)[..., p:]                                  # [n*H, m*k*C, W]
    y = y.transpose(1, 2).reshape(n, H, W, m, k, C)
    out = y[:, :, :, :, p]
    for i in range(k):
        shift = i - p                                                                 # out[r] += y_i[r + shift]
        if shift > 0:
            out = out + F.pad(y[:, shift:, :, :, i], (0, 0, 0, 0, 0, 0, 0, shift))
        elif shift < 0:
            out = out + F.pad(y[:, :shift, :, :, i], (0, 0, 0, 0, 0, 0, -shift, 0))
    return out


# _conv_block, or its compiled form once BudgieViT.compile_layers has run (shared by every conv of every layer)
_CONV_BLOCK = {"fn": _conv_block}


def depthwise_conv2d(x, weight, rows=None):
    """x [n, H, W, C] (channels last), weight [C, k, k] (k odd) -> [n, H, W, C]: out[c, r, s] = sum_ij weight[c, i, j]
    * x[c, r + i - p, s + j - p], p = k // 2, zero outside each image.

    On a GPU with the causal-conv1d kernel (k <= 4) it is built from 1-D convs that run on that kernel: every image
    row is one sequence, the k kernel rows are k stacked copies of the channels in ONE call, each made centred by
    padding p zeros on the right and dropping the first p outputs, and the k results are summed with kernel row i
    shifted by i - p rows. Elsewhere (the CPU) it is one oneDNN depthwise conv2d. rows=True/False forces a path."""
    k = weight.shape[-1]
    if rows is None:
        rows = _use_rows(x, k, x.shape[-1])
    return _conv_block(x, weight[None], rows)[:, :, :, 0]


def packed_convs(convs, x, layout, index=None):
    """The DepthwiseConv2ds `convs` (same channels and k) on x [patches of all images, C] (Layout order), each image
    over its own grid -> one [patches, C] per conv. They share one scatter into the grid, one kernel call per run of
    same-shape images and one gather back. index (optional, [patches]): return the rows in that order instead
    (window_packing's order), folded into the gather."""
    C = x.shape[-1]
    weight = torch.stack([c.weight for c in convs])                                   # [m, C, k, k]
    rows = _use_rows(x, weight.shape[-1], len(convs) * C)
    if layout.keep_idx is not None:                 # dropped patches are zeros in the grid
        x = x.new_zeros(layout.n_dense, C).index_copy(0, layout.keep_idx, x)
    block = _CONV_BLOCK["fn"] if rows else _conv_block      # the oneDNN path is one conv call (and fails dynamic in Inductor)
    outs = [block(x[start:start + n * h * w].view(n, h, w, C), weight, rows).reshape(n * h * w, len(convs), C)
            for h, w, _, n, start in layout.runs]
    out = outs[0] if len(outs) == 1 else torch.cat(outs)
    if layout.keep_idx is not None:
        index = layout.keep_idx if index is None else layout.keep_idx[index]
    if index is not None:
        out = out[index]
    return out.unbind(1)


class DepthwiseConv2d(nn.Module):
    """A k x k depthwise conv over each image's patch grid (zero padding at the image's edge, so images never mix),
    one filter per channel, no bias. Starts as the identity (only the centre tap is 1), as Budgie's CausalConv does."""

    def __init__(self, channels, k):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.zeros(channels, k, k))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.weight[:, self.k // 2, self.k // 2] = 1.0

    def forward(self, x):
        """x [images, H, W, C] (channels last)."""
        return depthwise_conv2d(x, self.weight)

    def packed(self, x, layout):
        """x [patches of all images, C] (Layout order) -> the same, each image convolved over its own grid; one call
        per run of same-shape images."""
        return packed_convs([self], x, layout)[0]


def patches_to_image(patches, h, w, patch, channels):
    """[images, h*w, patch*patch*channels] row-major patches, each (y, x, channel) flattened (processing_budgie's
    layout) -> the images [images, h*patch, w*patch, channels] (channels last)."""
    n = patches.shape[0]
    return (patches.reshape(n, h, w, patch, patch, channels).permute(0, 1, 3, 2, 4, 5)
            .reshape(n, h * patch, w * patch, channels))


class ConvStem(nn.Module):
    """The patch embedding as a convolutional stem (Xiao et al. 2021, "Early convolutions help transformers see
    better"), in separable form: log2(patch_size) stages, each a k x k depthwise conv over the full-resolution image
    (DepthwiseConv2d), a 2 x 2 space-to-depth (halving the resolution, 4x the channels) and a Linear to the stage's
    width, then RMSNorm + SiLU on every stage but the last. Widths: num_channels -> *stem -> hidden_size. Unlike a
    Linear patch embedding, a patch's vector sees the pixels around the patch too."""

    def __init__(self, t):
        super().__init__()
        widths = [t["num_channels"], *t["stem"], t["hidden_size"]]
        self.patch, self.channels = t["patch_size"], t["num_channels"]
        k = t["conv"]
        self.convs = nn.ModuleList([DepthwiseConv2d(c, k) for c in widths[:-1]]) if k else None
        self.proj = nn.ModuleList([nn.Linear(4 * a, b) for a, b in zip(widths, widths[1:])])
        self.norms = nn.ModuleList([RMSNorm(b, t["rms_norm_eps"]) for b in widths[1:-1]])

    def images(self, img):
        """img [images, H, W, channels] -> [images * H / patch * W / patch, hidden_size], each image row-major."""
        x = img
        for s, proj in enumerate(self.proj):
            if self.convs is not None:
                x = self.convs[s](x)
            n, H, W, C = x.shape
            x = x.reshape(n, H // 2, 2, W // 2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(n, H // 2, W // 2, 4 * C)  # (dy, dx, C)
            x = proj(x)
            if s < len(self.norms):
                x = F.silu(self.norms[s](x))
        return x.reshape(-1, x.shape[-1])

    def forward(self, pixel_values, layout):
        dtype = self.proj[0].weight.dtype
        outs = [self.images(patches_to_image(pixel_values[first:first + n, :h * w].to(dtype), h, w, self.patch, self.channels))
                for h, w, first, n, _ in layout.runs]
        return outs[0] if len(outs) == 1 else torch.cat(outs)


def _pad_row(x):
    return torch.cat([x, x.new_zeros(1, *x.shape[1:])])


def window_attention(q, k, v, layout):
    """q, k, v [n, heads, D] packed; every patch attends to the patches of its window exactly."""
    if use_blocks(q):                                   # windows end to end, no padding, one xformers / flash call
        order, inverse, seqlens = layout.window_packing()
        return block_attention(q[order], k[order], v[order], seqlens, q.shape[-1] ** -0.5)[inverse]
    idx, ok = layout.windows, layout.window_ok
    qw, kw, vw = (_pad_row(x)[idx].transpose(1, 2) for x in (q, k, v))         # [windows, heads, window^2, D]
    out = F.scaled_dot_product_attention(qw, kw, vw, attn_mask=ok[:, None, None, :]).transpose(1, 2)
    return q.new_zeros(q.shape).index_copy(0, idx[ok], out[ok])


def sparse_attention_2d(q, k, v, k_raw, h, w, spec, pool_score):
    """Compressed + selected attention over one image of h x w patches (row-major). q, k [T, heads, D] after
    rotary, k_raw the keys before it, v [T, heads, D]. Returns [T, heads, D]."""
    m, W, n, theta = spec["compress"], spec["window"], spec["select"], spec["rope_theta"]
    T, H, D = q.shape
    scale = D**-0.5
    dev, cd = q.device, q.dtype
    blk = grid_squares(h, w, m, T, device=dev)                                 # [nb, m*m] tokens of each block
    tok_ok = blk < T
    blk_ok = tok_ok.any(-1)                                                    # [nb]
    nb, g = blk.shape
    qp, kp, vp, krp = (_pad_row(x).permute(1, 0, 2)[None] for x in (q, k, v, k_raw))   # [1, heads, T + 1, D]

    # compressed keys / values: pooled per block (block-major), the keys rotated at the block's centre
    flat = blk.reshape(-1)
    kc, vc, _ = compress_kv(krp[:, :, flat], vp[:, :, flat], pool_score, g, key_ok=tok_ok.reshape(1, -1))
    nbc = -(-w // m)                                                           # blocks per row (grid padded to m)
    centre = (m - 1) / 2
    br = torch.arange(nb, device=dev) // nbc
    bc = torch.arange(nb, device=dev) % nbc
    cos, sin = rotary_angles(br * m + centre, bc * m + centre, D, theta, spec.get("rope_extension"))
    kc = apply_rotary(kc, cos, sin)                                            # [1, heads, nb, D]

    # each block's window: blocks per window side = W // m
    per = W // m
    win = (br // per) * -(-w // W) + bc // per                                 # [nb] window id of each block
    win_tok = grid_squares(h, w, W, T, device=dev)                             # [windows, W*W]
    locc = win_tok[win]                                                        # [nb, W*W] local keys of each group
    loc_ok = (locc < T)[None, :, None, :]                                      # [1, nG, 1, Lw]

    qg = qp[:, :, blk][:, :, None]                                             # [1, heads, 1, nb, g, D]
    # selection: the group's summed softmax over the compressed blocks (no gradient, as in sparse.py)
    with torch.no_grad():
        S = torch.zeros(nb, nb, device=dev, dtype=kc.dtype)
        step = max(1, BUDGET // max(1, H * g * nb))
        kcq = kc[0].to(cd)
        for a in range(0, nb, step):
            z = min(nb, a + step)
            lg = torch.einsum("hngd,hjd->hngj", qg[0, :, 0, a:z], kcq).to(S.dtype) * scale
            p = torch.softmax(lg.masked_fill(~blk_ok, NEG), -1) * tok_ok[a:z, :, None]
            S[a:z] = p.sum((0, 2))
    nsel = min(n, nb)
    cand = blk_ok[None, :] & (win[None, :] != win[:, None])                    # not the group's own window
    top, idx = S.masked_fill(~cand, NEG).topk(nsel, -1)                       # [nb, nsel]
    sel = blk[idx].reshape(nb, nsel * g)[None]                                 # [1, nG, L]
    sel_ok = ((top > NEG)[..., None] & tok_ok[idx]).reshape(nb, nsel * g)[None]

    c_mask = blk_ok[None, None, :].expand(1, nb, nb)
    L, Lw = sel.shape[-1], locc.shape[-1]
    per_group = H * g * (nb + L + Lw) + 2 * H * (L + Lw) * D
    step = max(1, BUDGET // per_group)
    outs = []
    for a in range(0, nb, step):
        z = min(nb, a + step)
        args = (qg[:, :, :, a:z], kp, vp, kc, vc, c_mask[:, a:z], sel[:, a:z], sel_ok[:, a:z], locc[a:z],
                loc_ok[:, a:z], None, scale)
        if torch.is_grad_enabled() and nb > step:
            outs.append(checkpoint(_attend_groups, *args, use_reentrant=False))
        else:
            outs.append(_attend_groups(*args))
    out = torch.cat(outs, 3)[0, :, 0].permute(1, 2, 0, 3).reshape(nb * g, H, D)   # [tokens of blk order, heads, D]
    ok = tok_ok.reshape(-1)
    return q.new_zeros(T, H, D).index_copy(0, flat[ok], out[ok].to(cd))


def flex_fits(spec):
    """Whether flex_sparse_attention_2d's layout works for this spec: a tile (sparse.FLEX_BLOCK queries or keys) holds
    whole compress x compress blocks, and a window whole tiles."""
    from .sparse import FLEX_BLOCK
    m, W = spec["compress"], spec["window"]
    return W % m == 0 and FLEX_BLOCK % (m * m) == 0 and (W * W) % FLEX_BLOCK == 0


def flex_length(n):
    """Padded query length for FlexAttention: n rounded up to a multiple of max(1,024, the largest power of two <= n / 4),
    so the compiled kernel sees a few lengths (each one compiles once) and at most a quarter is padding."""
    step = max(1024, 1 << max(0, n.bit_length() - 3))
    return -(-n // step) * step


@functools.lru_cache(maxsize=256)
def _window_order(h, w, W, m):
    """(idx [Tp], inverse [h * w], block rows [Tp / m^2], block cols) on the host for an h x w row-major image:
    the grid padded to whole W x W windows and read window by window (row-major), inside a window block by block
    (m x m blocks, row-major), inside a block patch by patch (row-major). idx holds each position's patch, or h * w
    for padding; inverse is each patch's position."""
    T = h * w
    Hp, Wp = -(-h // W) * W, -(-w // W) * W
    a = W // m

    def order(x):
        return x.reshape(Hp // W, a, m, Wp // W, a, m).permute(0, 3, 1, 4, 2, 5).reshape(-1)

    grid = torch.full((Hp, Wp), T, dtype=torch.long)
    grid[:h, :w] = torch.arange(T).view(h, w)
    idx = order(grid)
    rows = order(torch.arange(Hp)[:, None].expand(Hp, Wp))
    cols = order(torch.arange(Wp)[None, :].expand(Hp, Wp))
    real = idx < T
    inverse = torch.empty(T, dtype=torch.long)
    inverse[idx[real]] = torch.arange(idx.numel())[real]
    return idx, inverse, rows[::m * m] // m, cols[::m * m] // m


@torch.compiler.disable
def flex_sparse_attention_2d(q, k, v, k_raw, h, w, spec, pool_score):
    """sparse_attention_2d's result through FlexAttention (kernel "vision_flex"): no attention scores materialized,
    no chunk recompute. The image is put in window order (_window_order): every m x m block is m^2 consecutive
    positions and every window W^2 consecutive positions, so the query groups, the selected blocks and the local
    windows are all runs of positions and one block-sparse mask over [exact keys | pooled keys] expresses them. The
    selection is computed exactly as in sparse_attention_2d (same scores, same candidates, same top-k).

    Padding (the grid's padding to whole windows, then the length to flex_length) is masked as keys; padding queries
    see the pooled keys only and are dropped. Everything a compiled kernel sees (lengths, the mask's captured tensors
    and constants) depends on the padded length only, so images of different sizes share compiled code."""
    from torch.nn.attention.flex_attention import BlockMask
    from . import sparse
    m, W, n, theta = spec["compress"], spec["window"], spec["select"], spec["rope_theta"]
    T, H, D = q.shape
    g, WW, Bs = m * m, W * W, sparse.FLEX_BLOCK
    dev, cd = q.device, q.dtype
    scale = D**-0.5
    idx_h, inverse_h, brow_h, bcol_h = _window_order(h, w, W, m)
    Tp = idx_h.numel()
    nbp = Tp // g
    Tq = flex_length(Tp)                               # a multiple of 1,024: of W^2 = 256 and of the tile
    nGq = Tq // g                                      # query groups / exact blocks at the padded length
    Tc = -(-nGq // Bs) * Bs                            # pooled keys, padded to whole tiles
    idx, inverse, brow, bcol = (_to_device(t, dev) for t in (idx_h, inverse_h, brow_h, bcol_h))
    ok = idx < T

    qr, kr, vr, krr = (_pad_row(x)[idx] for x in (q, k, v, k_raw))           # [Tp, H, D], window order
    # pooled keys / values of every block (block = g consecutive positions), keys rotated at the block's centre
    kc, vc, blk_ok = compress_kv(krr.permute(1, 0, 2)[None], vr.permute(1, 0, 2)[None], pool_score, g, key_ok=ok[None])
    blk_ok = blk_ok[0]                                                         # [nbp]
    centre = (m - 1) / 2
    cos, sin = rotary_angles(brow * m + centre, bcol * m + centre, D, theta, spec.get("rope_extension"))
    kc = apply_rotary(kc, cos, sin)                                            # [1, H, nbp, D]

    # selection, as sparse_attention_2d: each group's summed softmax over the pooled blocks, its own window excluded
    win = torch.arange(nbp, device=dev) // (WW // g)
    with torch.no_grad():
        qg = qr.view(nbp, g, H, D).permute(2, 0, 1, 3)                         # [H, groups, g, D]
        tok_ok = ok.view(nbp, g)
        S = torch.zeros(nbp, nbp, device=dev, dtype=kc.dtype)
        step = max(1, BUDGET // max(1, H * g * nbp))
        kcq = kc[0].to(cd)
        for a in range(0, nbp, step):
            z = min(nbp, a + step)
            lg = torch.einsum("hngd,hjd->hngj", qg[:, a:z], kcq).to(S.dtype) * scale
            p = torch.softmax(lg.masked_fill(~blk_ok, NEG), -1) * tok_ok[a:z, :, None]
            S[a:z] = p.sum((0, 2))
        cand = blk_ok[None, :] & (win[None, :] != win[:, None])
        top, pick = S.masked_fill(~cand, NEG).topk(min(n, nbp), -1)
        sel = torch.zeros(nGq, nGq, dtype=torch.bool, device=dev)
        sel[:nbp].scatter_(1, pick, top > NEG)                                 # [groups, blocks] at the padded size

    def pad(x, length):                                                        # [1, H, L, D] -> [1, H, length, D]
        return F.pad(x, (0, 0, 0, length - x.shape[2]))

    qq = pad(qr.permute(1, 0, 2)[None], Tq)
    kk = torch.cat([pad(kr.permute(1, 0, 2)[None], Tq), pad(kc.to(cd), Tc)], 2)
    vv = torch.cat([pad(vr.permute(1, 0, 2)[None], Tq), pad(vc.to(cd), Tc)], 2)
    key_ok = torch.cat([ok, ok.new_zeros(Tq - Tp)])                            # [Tq]
    pool_ok = torch.cat([blk_ok, blk_ok.new_zeros(Tc - nbp)])                  # [Tc]

    def mask_mod(b, hh, q_idx, kv_idx):
        ke = torch.clamp(kv_idx, max=Tq - 1)
        exact = (kv_idx < Tq) & key_ok[ke]
        local = ke // WW == q_idx // WW
        chosen = sel[q_idx // g, ke // g]
        pooled = (kv_idx >= Tq) & pool_ok[torch.clamp(kv_idx - Tq, min=0, max=Tc - 1)]
        return (exact & (local | chosen)) | pooled

    # tiles: exact tiles = the query tile's window (local) and every tile holding a block one of its groups selected;
    # a local tile with no padding key is full (every pair passes), pooled tiles are full when no block in them is empty
    nQt, nCt, bpt, tpw = Tq // Bs, Tc // Bs, Bs // g, WW // Bs
    t = torch.arange(nQt, device=dev)
    local_t = t[:, None] // tpw == t[None, :] // tpw
    sel_t = sel.view(nQt, bpt, nQt, bpt).any(3).any(1)
    key_full = key_ok.view(nQt, Bs).all(-1)
    pool_t = pool_ok.view(nCt, Bs)
    exact_need, exact_full = local_t | sel_t, local_t & key_full[None, :]
    need = torch.cat([exact_need, pool_t.any(-1)[None].expand(nQt, nCt)], -1)[None]
    full = torch.cat([exact_full, pool_t.all(-1)[None].expand(nQt, nCt)], -1)[None]
    block_mask = BlockMask.from_kv_blocks(*sparse._tile_blocks(need & ~full), *sparse._tile_blocks(full), BLOCK_SIZE=Bs,
                                          mask_mod=mask_mod, seq_lengths=(Tq, Tq + Tc))
    fn = sparse._compiled_flex() if q.is_cuda else sparse.dense_flex          # FlexAttention has no CPU backward
    out = fn(qq, kk, vv, block_mask=block_mask, scale=scale, kernel_options=sparse.FLEX_KERNEL_OPTIONS)
    return out[0].permute(1, 0, 2)[inverse].to(cd)                             # [T, H, D], row-major again


def global_attention(q, k, v, k_raw, layout, spec, pool_score):
    """The global layers: full attention up to dense_max_patches patches, compressed + selected above. Consecutive
    dense images with the same number of patches go through one batched SDPA; the packed sequence is cut with one
    split (per-image slices cost a full-size gradient buffer each in the backward pass)."""
    groups = []                                         # [first patch, images, patches each, dense, (h, w)]
    for h, w, off, count in layout.spans:
        dense = h * w <= spec["dense_max_patches"] or layout.dense_global
        if layout.keep_idx is not None and not dense:
            raise NotImplementedError(f"keep (masked patches) with a {h} x {w} image: compressed + selected attention "
                                      f"needs the full grid; masked images must be <= dense_max_patches patches")
        if groups and dense and groups[-1][3] and groups[-1][2] == count:
            groups[-1][1] += 1
        else:
            groups.append([off, 1, count, dense, (h, w)])
    sizes = [n * c for _, n, c, _, _ in groups]
    T, H, D = q.shape
    outs = []
    for (_, n, c, dense, (h, w)), qi, ki, vi, kri in zip(groups, *(x.split(sizes) for x in (q, k, v, k_raw))):
        if c == 0:
            outs.append(qi)
        elif dense and use_blocks(qi):
            outs.append(block_attention(qi, ki, vi, [c] * n, D ** -0.5))
        elif dense:
            qb, kb, vb = (x.view(n, c, H, D).transpose(1, 2) for x in (qi, ki, vi))
            outs.append(F.scaled_dot_product_attention(qb, kb, vb).transpose(1, 2).reshape(n * c, H, D))
        elif use("vision_flex", qi) and flex_fits(spec):
            outs.append(flex_sparse_attention_2d(qi, ki, vi, kri, h, w, spec, pool_score))
        else:
            outs.append(sparse_attention_2d(qi, ki, vi, kri, h, w, spec, pool_score))
    return outs[0] if len(outs) == 1 else torch.cat(outs)


class VisionAttention(nn.Module):
    def __init__(self, t, is_global):
        super().__init__()
        self.t, self.is_global = t, is_global
        self.heads, self.head_dim = t["num_attention_heads"], t["head_dim"]
        d, inner = t["hidden_size"], t["num_attention_heads"] * t["head_dim"]
        # as in the text model, Q reads a depthwise conv of the input and K/V read a second one (here 2-D, k x k)
        self.q_conv = DepthwiseConv2d(d, t["conv"]) if t["conv"] else None
        self.kv_conv = DepthwiseConv2d(d, t["conv"]) if t["conv"] else None
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.kv_proj = nn.Linear(d, 2 * inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)
        self.q_norm = QKNorm(self.head_dim, t["rms_norm_eps"])
        self.k_norm = QKNorm(self.head_dim, t["rms_norm_eps"])
        # weights of the keys pooled into a compressed block (global layers only); zero = the plain mean
        self.pool_score = nn.Parameter(torch.zeros(self.heads, self.head_dim)) if is_global else None

    def project(self, xq, xkv, cos, sin):
        """The per-patch part (no layout): projections, QK-norm, rotary. BudgieViT.compile_layers compiles it.
        q, k and k_raw come out in v's dtype (under autocast the norms' fp32 weights would otherwise make them fp32)."""
        n = xq.shape[0]
        q = self.q_proj(xq).view(n, self.heads, self.head_dim)
        k, v = self.kv_proj(xkv).view(n, 2, self.heads, self.head_dim).unbind(1)
        q, k_raw = self.q_norm(q), self.k_norm(k)
        q, k = rotate(q, cos, sin), rotate(k_raw, cos, sin)
        return q.to(v.dtype), k.to(v.dtype), v, k_raw.to(v.dtype)

    def windowed_fused(self, x):
        """Whether this layer runs its windows on xformers in window order (see forward)."""
        return not self.is_global and use_blocks(x)

    def forward(self, x, cos, sin, layout, windowed=None):
        """-> the attention output before o_proj, [patches, heads * head_dim]. windowed = (order, cos, sin) (the
        window_packing order and the angles in it; BudgieViT passes it when windowed_fused): Q, K and V are made
        directly in window order (the order folded into the convs' gather) and the output stays in it; VisionLayer
        puts it back with the inverse inside its compiled mid."""
        order = None
        if windowed is not None:
            order, cos, sin = windowed
        if self.q_conv is not None:
            xq, xkv = packed_convs([self.q_conv, self.kv_conv], x, layout, index=order)
        else:
            xq = xkv = x if order is None else x[order]
        q, k, v, k_raw = self.project(xq, xkv, cos, sin)
        # attention in the dtype of q, k, v: autocast (the tower's compute dtype) stays out of the sparse maths
        with torch.autocast(x.device.type, enabled=False):
            if order is not None:
                _, _, seqlens = layout.window_packing()
                out = block_attention(q, k, v, seqlens, q.shape[-1] ** -0.5)
            elif self.is_global:
                out = global_attention(q, k, v, k_raw, layout, self.t, self.pool_score)
            else:
                out = window_attention(q, k, v, layout)
        return out.reshape(x.shape[0], -1)


class VisionFeedForward(nn.Module):
    """Budgie's deep FFN with its conv made 2-D (k x k depthwise over the image, not causal): conv, then d -> w1 ->
    ... -> wn -> d, SiLU after every hidden layer except the middle one (n // 2), which gets the centred dSiLU."""

    def __init__(self, t):
        super().__init__()
        self.conv = DepthwiseConv2d(t["hidden_size"], t["conv"]) if t["conv"] else None
        widths = [t["hidden_size"], *t["intermediate_size"], t["hidden_size"]]
        self.layers = nn.ModuleList([nn.Linear(widths[i], widths[i + 1], bias=False) for i in range(len(widths) - 1)])
        hidden = len(widths) - 2
        self.activations = nn.ModuleList([CenteredDSiLU() if i == hidden // 2 else nn.SiLU() for i in range(hidden)])

    def core(self, x, residual=None):
        """The linear layers and activations (no layout), plus `residual` if given. BudgieViT.compile_layers compiles it."""
        for linear, activation in zip(self.layers[:-1], self.activations):
            x = activation(linear(x))
        x = self.layers[-1](x)
        return x if residual is None else residual + x

    def forward(self, x, layout, residual=None):
        return self.core(packed_convs([self.conv], x, layout)[0] if self.conv is not None else x, residual)


class VisionLayer(nn.Module):
    def __init__(self, t, is_global):
        super().__init__()
        self.attn_norm = RMSNorm(t["hidden_size"], t["rms_norm_eps"])
        self.attn = VisionAttention(t, is_global)
        self.ffn_norm = RMSNorm(t["hidden_size"], t["rms_norm_eps"])
        self.ffn = VisionFeedForward(t)

    def pre(self, x):
        return self.attn_norm(x)

    def mid(self, x, a, inverse=None):
        """x + o_proj(attention), and that normed for the FFN. inverse: a is in window order, put back first."""
        if inverse is not None:
            a = a[inverse]
        x = x + self.attn.o_proj(a)
        return x, self.ffn_norm(x)

    def forward(self, x, cos, sin, layout, windowed=None):
        """windowed: (order, inverse, cos, sin) in window order, used when this layer is windowed on xformers."""
        if windowed is not None and self.attn.windowed_fused(x):
            order, inverse, cos_w, sin_w = windowed
            x, h = self.mid(x, self.attn(self.pre(x), cos, sin, layout, (order, cos_w, sin_w)), inverse)
        else:
            x, h = self.mid(x, self.attn(self.pre(x), cos, sin, layout))
        return self.ffn(h, layout, residual=x)


class BudgieViT(nn.Module):
    """The vision tower: the patch embedding (a ConvStem, or a Linear when `stem` is None), num_hidden_layers
    VisionLayers (every global_every-th one global, the rest windowed), a final RMSNorm. Works on the packed patches
    of all images."""

    def __init__(self, t):
        super().__init__()
        self.t = t
        self.stem = ConvStem(t) if t["stem"] is not None else None
        self.patch_embed = None if self.stem is not None else nn.Linear(t["num_channels"] * t["patch_size"] ** 2, t["hidden_size"])
        self.layers = nn.ModuleList([VisionLayer(t, (i + 1) % t["global_every"] == 0) for i in range(t["num_hidden_layers"])])
        self.norm = RMSNorm(t["hidden_size"], t["rms_norm_eps"])
        self.gradient_checkpointing = False   # set by a trainer: recompute each layer in the backward pass
        # set by train_tower_mae.py: with keep (masked patches), the global layers attend in full among the kept
        # patches of an image of any size (MAE keeps a quarter: 4,096 of a 4,096-token image's 16,384), instead of
        # refusing images above dense_max_patches, which compressed + selected attention would need whole
        self.masked_dense_global = False

    def compile_layers(self, stem=True, **kwargs):
        """torch.compile the per-patch parts of every layer (norms, projections, QK-norm, rotary, the window-order
        gather back, the FFN's linear layers and activations, both residual adds), the final norm, the 2-D convs'
        block (_conv_block: the copies around the causal-conv1d kernel) and, with stem, the conv stem's
        full-resolution part, with dynamic shapes so any number of patches reuses one graph (the stem: automatic,
        static until a second shape shows up). What stays eager is per layout: the convs' scatter / gather, the
        global attention's grouping and the attention kernels themselves. All layers share the compiled code (their
        parameters are graph inputs). Calling it again does nothing."""
        if getattr(self, "_compiled", False):
            return self
        kwargs.setdefault("dynamic", True)
        for layer in self.layers:
            layer.pre = torch.compile(layer.pre, **kwargs)
            layer.mid = torch.compile(layer.mid, **kwargs)
            layer.attn.project = torch.compile(layer.attn.project, **kwargs)
            layer.ffn.core = torch.compile(layer.ffn.core, **kwargs)
        self.norm.forward = torch.compile(self.norm.forward, **kwargs)
        if _CONV_BLOCK["fn"] is _conv_block:
            _CONV_BLOCK["fn"] = torch.compile(_conv_block, **kwargs)
        if stem and self.stem is not None:
            self.stem.images = torch.compile(self.stem.images, **{**kwargs, "dynamic": None})
        self._compiled = True
        return self

    def forward(self, pixel_values, pixel_attention_mask, spatial_shapes, keep=None):
        """-> [patches of all images, hidden_size], image after image, each row-major. With keep (bool [all patches],
        Layout order) only the kept patches, in order: the dropped ones' pixels are zeroed before the stem and they
        are left out of every layer (masked image modelling; images of at most dense_max_patches patches)."""
        layout = Layout(spatial_shapes, self.t["window"], pixel_values.device, keep,
                        dense_global=self.masked_dense_global and keep is not None)
        if keep is not None:                            # dropped patches' pixels never reach the stem
            # each image's valid patches come first (as the stem reads them): its keep slice goes to its first h * w
            # positions, built on the host (a boolean index_put on the GPU reads its count back to the host)
            per_image = torch.zeros(pixel_attention_mask.shape, dtype=torch.bool)
            for b, ((h, w), off) in enumerate(zip(layout.shapes, layout.offsets)):
                per_image[b, :h * w] = layout.keep_host[off:off + h * w]
            per_image = _to_device(per_image, pixel_values.device).to(pixel_values.dtype)
            pixel_values = pixel_values * per_image[..., None]
        if self.stem is not None:
            if self.gradient_checkpointing and torch.is_grad_enabled():   # full-resolution activations: recompute
                x = checkpoint(self.stem, pixel_values, layout, use_reentrant=False)
            else:
                x = self.stem(pixel_values, layout)
        else:
            x = self.patch_embed(pixel_values[pixel_attention_mask.bool()].to(self.patch_embed.weight.dtype))
        if layout.keep_idx is not None:
            x = x[layout.keep_idx]
        acc = torch.promote_types(x.dtype, torch.float32)
        cos, sin = (c.to(acc) for c in rotary_angles(layout.rows, layout.cols, self.t["head_dim"], self.t["rope_theta"]))
        # rope_extension (YaRN for images bigger than trained) in the global layers only: a windowed layer never sees
        # an offset past window - 1 at any image size, and its attention temperature should not change either
        ext = self.t.get("rope_extension")
        cos_g, sin_g = cos, sin
        if ext:
            cos_g, sin_g = (c.to(acc) for c in rotary_angles(layout.rows, layout.cols, self.t["head_dim"],
                                                             self.t["rope_theta"], ext))
        windowed = None                                 # window order for the windowed layers on xformers
        if any(layer.attn.windowed_fused(x) for layer in self.layers):
            order, inverse, _ = layout.window_packing()
            windowed = (order, inverse, cos[order], sin[order])
        for layer in self.layers:
            c, s = (cos_g, sin_g) if layer.attn.is_global else (cos, sin)
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, c, s, layout, windowed, use_reentrant=False)
            else:
                x = layer(x, c, s, layout, windowed)
        return self.norm(x)


def shuffle_index(shapes, s, device):
    """The gather that does the pixel shuffle for every image at once: [tokens * s * s] patch indices into the
    packed tower output, each output token's s x s square of patches in (dy, dx) order, tokens row-major, image after
    image. out[idx].view(-1, s * s * C) == the per-image view / permute."""
    idx, off = [], 0
    for h, w in shapes:
        g = torch.arange(h * w, device=device).view(h // s, s, w // s, s).permute(0, 2, 1, 3).reshape(-1)
        idx.append(g + off)
        off += h * w
    return torch.cat(idx)


class BudgieVision(nn.Module):
    def __init__(self, config: BudgieConfig):
        super().__init__()
        v = config.vision_config
        self.shuffle = v["pixel_shuffle"]
        self.tower = BudgieViT(v["tower"])
        width = v["tower"]["hidden_size"] * self.shuffle**2
        self.proj_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, config.hidden_size)
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size)
        # set by a trainer: tower and projector under torch.autocast to this dtype (fp32 weights stay the masters);
        # None = the weights' dtype. The attention itself runs in the dtype autocast gives Q, K, V (VisionAttention).
        self.compute_dtype = None

    def compile(self, **kwargs):
        """torch.compile the tower (BudgieViT.compile_layers) and the projector. Calling it again does nothing."""
        self.tower.compile_layers(**kwargs)
        if not getattr(self, "_compiled", False):
            self.project = torch.compile(self.project, **{"dynamic": True, **kwargs})
            self._compiled = True
        return self

    def project(self, h):
        """Pixel-shuffled tower output [tokens, s*s*C] -> [tokens, hidden_size]."""
        return self.fc2(F.gelu(self.fc1(self.proj_norm(h.to(self.fc1.weight.dtype)))))

    def forward(self, pixel_values, pixel_attention_mask, spatial_shapes):
        """-> [sum over images of rows * cols / pixel_shuffle^2, hidden_size]: every image's tokens, row-major, image
        after image."""
        s = self.shuffle
        shapes = [tuple(int(n) for n in hw) for hw in spatial_shapes.tolist()]
        for (h, w), valid in zip(shapes, pixel_attention_mask.sum(1).tolist()):
            if h % s or w % s or h * w != valid:
                raise ValueError(f"image patch grid {h} x {w} must be a multiple of pixel_shuffle {s} each way and match its "
                                 f"{valid} unpadded patches (BudgieProcessor sizes images this way)")
        dt = self.compute_dtype
        with torch.autocast(pixel_values.device.type, dtype=dt or torch.float32, enabled=dt is not None):
            out = self.tower(pixel_values, pixel_attention_mask, spatial_shapes)
            h = out[shuffle_index(shapes, s, out.device)].view(-1, s * s * out.shape[-1])
            return self.project(h)
