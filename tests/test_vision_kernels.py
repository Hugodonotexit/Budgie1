"""The vision tower's fused-kernel paths (kernels.block_attention, rope_packed) on the CPU: the kernels themselves
need CUDA, so a reference block attention stands in for xformers, and what is tested is everything around it (the
window packing, its inverse, the block lengths). kernels.self_check runs the real kernels against SDPA on the GPU."""

import pytest
import torch
import torch.nn.functional as F

from budgie import vision
from budgie.vision import Layout, global_attention, window_attention

SHAPES = torch.tensor([[6, 20], [4, 4], [6, 20], [17, 5], [3, 3]])


def reference_block_attention(q, k, v, seqlens, scale):
    """What xformers computes with a BlockDiagonalMask, one block at a time."""
    assert sum(seqlens) == q.shape[0] and all(n > 0 for n in seqlens)
    outs = []
    for qi, ki, vi in zip(q.split(seqlens), k.split(seqlens), v.split(seqlens)):
        outs.append(F.scaled_dot_product_attention(*(t.transpose(0, 1) for t in (qi, ki, vi)), scale=scale).transpose(0, 1))
    return torch.cat(outs)


@pytest.fixture
def fused(monkeypatch):
    def turn(on):
        monkeypatch.setattr(vision, "use", lambda name, x: on and name == "attention")
    monkeypatch.setattr(vision, "block_attention", reference_block_attention)
    return turn


def qkv(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, 3, 16, generator=g, dtype=torch.float64, requires_grad=True) for _ in range(3)]


@pytest.mark.parametrize("ratio", [None, 0.25, 0.02])
@pytest.mark.parametrize("kind", ["window", "global"])
def test_packed_attention_equals_the_padded_sdpa_path(fused, ratio, kind):
    total = int((SHAPES[:, 0] * SHAPES[:, 1]).sum())
    keep = None if ratio is None else torch.rand(total, generator=torch.Generator().manual_seed(3)) < ratio
    layout = Layout(SHAPES, 4, "cpu", keep)
    spec = {"dense_max_patches": 1 << 30}
    run = (lambda q, k, v: window_attention(q, k, v, layout)) if kind == "window" else \
          (lambda q, k, v: global_attention(q, k, v, k, layout, spec, None))
    results = []
    for on in (False, True):
        fused(on)
        q, k, v = qkv(layout.n)
        out = run(q, k, v)
        out.backward(torch.ones_like(out) + out.detach())
        results.append((out, q.grad, k.grad, v.grad))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)


def test_window_packing_is_a_permutation_by_window():
    keep = torch.rand(int((SHAPES[:, 0] * SHAPES[:, 1]).sum()), generator=torch.Generator().manual_seed(5)) < 0.3
    layout = Layout(SHAPES, 4, "cpu", keep)
    order, inverse, seqlens = layout.window_packing()
    assert sorted(order.tolist()) == list(range(layout.n)) and sum(seqlens) == layout.n and 0 not in seqlens
    torch.testing.assert_close(order[inverse], torch.arange(layout.n))
    assert layout.window_packing()[0] is order          # built once per layout


def test_rotate_without_liger_is_apply_rotary():
    rows, cols = torch.randint(0, 9, (20,)), torch.randint(0, 9, (20,))
    cos, sin = (c.float() for c in vision.rotary_angles(rows, cols, 16, 10000.0))
    x = torch.randn(20, 3, 16)
    torch.testing.assert_close(vision.rotate(x, cos, sin), vision.apply_rotary(x, cos[:, None], sin[:, None]))
