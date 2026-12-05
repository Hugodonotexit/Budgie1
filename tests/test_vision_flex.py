"""flex_sparse_attention_2d (the tower's compressed + selected attention through FlexAttention, kernel "vision_flex")
against sparse_attention_2d: outputs and every gradient, on the CPU through sparse.dense_flex (the same block mask,
computed densely). 2026-12-01."""
import pytest
import torch

from budgie.configuration_budgie import DEFAULT_VISION_CONFIG
from budgie.vision import _window_order, flex_fits, flex_length, flex_sparse_attention_2d, sparse_attention_2d

TOWER = DEFAULT_VISION_CONFIG["tower"]


def _run(fn, leaves, h, w, spec):
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    out = fn(*leaves[:4], h, w, spec, leaves[4])
    g = torch.randn_like(out, generator=torch.Generator().manual_seed(1))
    (out * g).sum().backward()
    return [out] + [t.grad for t in leaves]


@pytest.mark.parametrize("h,w,select", [(38, 50, 3), (40, 40, 16), (18, 70, 5), (64, 72, 16), (6, 130, 4)])
def test_flex_matches_eager(h, w, select):
    torch.manual_seed(h * 1000 + w)
    spec = dict(TOWER, select=select)
    assert flex_fits(spec)
    T, H, D = h * w, 2, 32
    leaves = [torch.randn(T, H, D, dtype=torch.float64) for _ in range(4)] + [0.3 * torch.randn(H, D, dtype=torch.float64)]
    a = _run(flex_sparse_attention_2d, leaves, h, w, spec)
    b = _run(sparse_attention_2d, leaves, h, w, spec)
    for name, x, y in zip(("out", "dq", "dk", "dv", "dk_raw", "dpool"), a, b):
        assert torch.allclose(x, y, atol=1e-9, rtol=1e-7), (name, (x - y).abs().max().item())


def test_window_order_is_a_permutation():
    for h, w in ((38, 50), (16, 16), (2, 130)):
        idx, inverse, brow, bcol = _window_order(h, w, 16, 4)
        T = h * w
        assert idx.numel() % 256 == 0 and (idx[inverse] == torch.arange(T)).all()
        assert ((idx < T).sum() == T) and len(brow) == idx.numel() // 16
        # every block of 16 positions is one 4 x 4 square of the grid
        first = idx.view(-1, 16)
        for b in range(0, len(first), 7):
            real = first[b][first[b] < T]
            if len(real):
                assert (real // w).max() - (real // w).min() < 4 and (real % w).max() - (real % w).min() < 4


def test_flex_length():
    assert flex_length(256) == 1024 and flex_length(5120) == 5120 and flex_length(5376) == 6144
    assert flex_length(32768) == 32768 and flex_length(33024) == 40960
    for n in range(256, 70000, 256):
        L = flex_length(n)
        assert L >= n and L % 1024 == 0 and (L - n) <= max(1024, n // 4)


@pytest.mark.parametrize("h,w,select", [(38, 50, 3), (64, 72, 16), (6, 130, 4)])
def test_tiles_cover_the_mask(h, w, select, monkeypatch):
    """The tile lists the GPU kernel walks: every (query, key) pair the mask allows is in a listed tile, and every tile
    listed as full allows every pair (FlexAttention skips mask_mod there)."""
    from torch.nn.attention.flex_attention import create_mask
    from budgie import sparse
    seen = {}
    real = sparse.dense_flex

    def spy(q, k, v, block_mask=None, **kw):
        seen["bm"], seen["shape"] = block_mask, (q.shape[2], k.shape[2])
        return real(q, k, v, block_mask=block_mask, **kw)
    monkeypatch.setattr(sparse, "dense_flex", spy)
    spec = dict(TOWER, select=select)
    T = h * w
    x = [torch.randn(T, 2, 16) for _ in range(4)]
    flex_sparse_attention_2d(*x, h, w, spec, torch.zeros(2, 16))
    bm, (Tq, KV) = seen["bm"], seen["shape"]
    Bs = sparse.FLEX_BLOCK
    dense = create_mask(bm.mask_mod, 1, 1, Tq, KV, device="cpu")[0, 0]
    tiles = dense.view(Tq // Bs, Bs, KV // Bs, Bs)
    any_t, all_t = tiles.any(3).any(1), tiles.all(3).all(1)
    listed = torch.zeros_like(any_t)
    full = torch.zeros_like(any_t)
    for qt in range(Tq // Bs):
        listed[qt, bm.kv_indices[0, 0, qt, :bm.kv_num_blocks[0, 0, qt]].long()] = True
        full[qt, bm.full_kv_indices[0, 0, qt, :bm.full_kv_num_blocks[0, 0, qt]].long()] = True
    assert not (listed & full).any()
    assert ((listed | full) | ~any_t).all(), "a tile with allowed pairs is not listed"
    assert (all_t | ~full).all(), "a tile listed as full has masked pairs"
    assert dense.any(1).all(), "every query (padding included) keeps a key"
