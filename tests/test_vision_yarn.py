"""The vision tower's rope_extension (YaRN / linear for images bigger than trained, 2026-11-13), on the CPU."""

import math

import pytest
import torch

from budgie.rotary import RotaryEmbedding
from budgie.vision import BudgieViT, apply_rotary, rotary_angles

from test_model import tiny_config
from test_vision import TINY_VISION, pixels

YARN = {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 16, "beta_fast": 8, "beta_slow": 1}


def plain_2d(rows, cols, head_dim, theta):
    """vision.rotary_angles as it was before rope_extension (backups/2026-11-13-vision-yarn)."""
    quarter = head_dim // 4
    inv = 1.0 / theta ** (torch.arange(quarter, dtype=torch.float64) / quarter)
    angles = torch.cat([rows.double()[:, None] * inv, cols.double()[:, None] * inv], dim=-1)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def grid(h, w):
    return torch.arange(h * w) // w, torch.arange(h * w) % w


def test_no_extension_is_bit_identical_to_the_old_rotary():
    r, c = grid(37, 53)
    for got, want in zip(rotary_angles(r, c, 128, 10000.0), plain_2d(r, c, 128, 10000.0)):
        assert torch.equal(got, want)


def test_factor_one_changes_nothing():
    r, c = grid(20, 30)
    for ext in ({**YARN, "factor": 1.0}, {"type": "linear", "factor": 1.0}):
        for got, want in zip(rotary_angles(r, c, 64, 10000.0, ext), plain_2d(r, c, 64, 10000.0)):
            assert torch.allclose(got, want, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ext", [YARN, {**YARN, "beta_fast": 32}, {"type": "linear", "factor": 1.5}])
def test_each_axis_is_the_text_models_rotary_on_half_the_dimensions(ext):
    """Row half (and column half) of the 2-D angles == RotaryEmbedding(head_dim / 2) with the same scaling."""
    D, n = 64, 300
    pos = torch.arange(n)
    want_cos, want_sin = (x[0] for x in RotaryEmbedding(D // 2, 10000.0, ext)(pos[None]))   # [n, D/2], fp32
    q = D // 4
    for rows, cols, half in ((pos, torch.zeros(n), 0), (torch.zeros(n), pos, 1)):
        cos, sin = rotary_angles(rows, cols, D, 10000.0, ext)
        for got, want in ((cos, want_cos), (sin, want_sin)):
            mine = torch.cat([got[:, half * q:(half + 1) * q], got[:, D // 2 + half * q:D // 2 + (half + 1) * q]], -1)
            assert torch.allclose(mine.float(), want, atol=2e-6)


def test_yarn_keeps_fast_frequencies_scales_slow_ones_and_the_temperature():
    D = 128
    ext = {**YARN, "original_max_position_embeddings": 128}                # the tower's square side at 4096 tokens
    pos = torch.tensor([1.0])
    _, s_plain = rotary_angles(pos, torch.zeros(1), D, 10000.0)
    cos, sin = rotary_angles(pos, torch.zeros(1), D, 10000.0, ext)
    m = 0.1 * math.log(2.0) + 1
    angle = torch.atan2(sin / m, cos / m)[0, :D // 4]                      # the row angles at position 1 = inv freq
    plain = torch.asin(s_plain[0, :D // 4])
    assert torch.allclose((cos**2 + sin**2)[0], torch.full((D,), m * m, dtype=torch.float64))
    assert torch.allclose(angle[0], plain[0])                              # 128 / 2 pi = 20 turns > beta_fast 8: kept
    assert torch.allclose(angle[-1], plain[-1] / 2)                        # far below one turn: divided by s
    partial = torch.atan2(*(x / m for x in rotary_angles(pos, torch.zeros(1), D, 10000.0, YARN)[::-1]))[0, 0]
    assert plain[0] / 2 < partial < plain[0]                               # 16 / 2 pi = 2.5 turns: on the ramp
    override = rotary_angles(pos, torch.zeros(1), D, 10000.0, {**YARN, "attention_factor": 1.0})
    assert torch.allclose(override[0] ** 2 + override[1] ** 2, torch.ones(1, D, dtype=torch.float64))


def test_scores_still_depend_only_on_the_row_and_column_offset():
    r, c = grid(5, 7)
    cos, sin = rotary_angles(r, c, 16, 10000.0, YARN)
    q, k = torch.randn(1, 16, dtype=torch.float64), torch.randn(1, 16, dtype=torch.float64)
    score = apply_rotary(q.expand(35, 16), cos, sin) @ apply_rotary(k.expand(35, 16), cos, sin).T
    by_offset = {}
    for i in range(35):
        for j in range(35):
            by_offset.setdefault((int(r[j] - r[i]), int(c[j] - c[i])), []).append(float(score[i, j]))
    assert all(max(v) - min(v) < 1e-12 for v in by_offset.values())


def tower(ext, **over):
    torch.manual_seed(0)
    return BudgieViT({**TINY_VISION["tower"], "rope_extension": ext, **over}).double().eval()


def run(model, grids):
    px = pixels(grids)
    return model(px["pixel_values"].double(), px["pixel_attention_mask"], px["spatial_shapes"])


def test_only_global_layers_use_the_extension():
    grids = [(6, 9), (3, 4)]                    # 12 x 18 and 6 x 8 patches; TINY's global layer is always sparse
    with torch.no_grad():
        plain = run(tower(None), grids)
        assert torch.allclose(run(tower({**YARN, "factor": 1.0}), grids), plain, atol=1e-12)
        assert not torch.allclose(run(tower(YARN), grids), plain, atol=1e-6)            # layer 1 is global
        no_global = {"global_every": 99}                                                 # both layers windowed
        assert torch.equal(run(tower(YARN, **no_global), grids), run(tower(None, **no_global), grids))


def test_old_configs_load_and_bad_extensions_are_refused():
    old = {**TINY_VISION, "tower": {k: v for k, v in TINY_VISION["tower"].items() if k != "rope_extension"}}
    assert tiny_config(vision_config=old).vision_config["tower"]["rope_extension"] is None
    good = tiny_config(vision_config={**TINY_VISION, "tower": {**TINY_VISION["tower"], "rope_extension": YARN}})
    assert good.vision_config["tower"]["rope_extension"] == YARN
    for bad in ({"type": "ntk", "factor": 2.0}, {"type": "yarn", "factor": 2.0}, {**YARN, "factor": 0.5},
                {**YARN, "attention_factor": 0.0}):
        with pytest.raises(ValueError):
            tiny_config(vision_config={**TINY_VISION, "tower": {**TINY_VISION["tower"], "rope_extension": bad}})
