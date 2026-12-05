# Fused branch kernels

CUDA kernels for the retention branch's chunked training path, one set per rule:

| Directory | Rule | Kernels (`torch.ops.<lib>.*`) |
|---|---|---|
| `gdn/` | Gated DeltaNet (`lin_rule: "gated_delta"`) | `fwd`, `out`, `bwd_pre`, `bwd_post` (`gdn_fused`) |
| `kda/` | KDA (`lin_rule: "kda"`) | the same four, plus `gate_fwd` / `gate_bwd`: the decay gate λ = min(λ_h · softplus(x + a_up) / ln 2, 1.25) and its cumulative sum, fused (`kda_fused`) |

They replace the per-chunk math of the hand-written backward path (`gated_delta_manual.py`, `kda_manual.py`). There is one
8-warp block per (row, 128-token chunk, head), and the dot products run as fp16 WMMA with fp32 accumulation. The
triangular solves use fp32 on the CUDA cores. The chunk-to-chunk state recurrence stays in `state_scan.py` (Triton).

KDA's per-channel decay does not factor out of the q·k and k·k products. The kernel folds it into the operands per
16-token sub-block instead: for row block I (first row b) and an earlier column block,
e^(g_i − g_j) = e^(g_i − g_b) · e^(g_b − g_j). Both factors are ≤ 1, so no fp16 operand overflows. The diagonal
16 × 16 blocks, whose factors are ≥ 1, run in fp32.

## Use

```bash
BUDGIE_BRANCH_MANUAL=1 BUDGIE_BRANCH_FUSED=1 python train.py ...   # plus BUDGIE_BRANCH_MM=fp16, _INV=1, _SCAN=triton as in training
```

The kernels run only where they apply: CUDA, fp16 raw projections, 128-token chunks, 128-dim heads, no cache and no
padding mask. Every other call takes the manual path. Requirements:

- a GPU of compute capability 7.0 or newer (developed on the V100, sm_70, and tested on the RTX 3060, sm_86);
- nvcc with the same CUDA major version as PyTorch.

On first use `fused.py` builds `build/<lib>.so` with `torch.utils.cpp_extension`, which takes about two minutes per
library. To build ahead of time, also on a machine without a GPU:

```bash
TORCH_CUDA_ARCH_LIST="7.0;8.6" python fused/kda/fused.py build
TORCH_CUDA_ARCH_LIST="7.0;8.6" python fused/gdn/fused.py build
```

Two environment variables adjust the build and load:

- `BUDGIE_FUSED_CXX=g++-12` sets nvcc's host compiler, for when the default gcc is newer than nvcc supports.
- `KDA_FUSED_SO` / `GDN_FUSED_SO` load a library built elsewhere.

## Tests

Each script compares the fused path and the production manual path against the manual `autograd.Function` in fp64. It
prints max |error| / max |reference| for the outputs and every gradient.

```bash
python fused/kda/test_fused.py --no-time   # 3 chunk cases (documents inside chunks, carried state, decays at the cap) + the fused gate; PASS below 1e-3
python fused/gdn/test_bwd.py --no-time
python fused/gdn/test_fwd.py
```

The results on an RTX 3060 (2026-12-05):

- KDA: every error is ≤ 7.5e-4, gate included.
- Gated DeltaNet: every error is ≤ 6.3e-4. The production fp16 path, which is not fused, reaches 8.8e-4.

## Speed

One retention branch, forward and backward, at 4,096 tokens and 32 heads × 128, measured on an RTX 3060 with the branch
module compiled:

| Rule | Path | Time | Held for backward |
|---|---|---|---|
| Gated DeltaNet | fused | 57.5 ms | 0.45 GiB |
| KDA | fused | 70.9 ms | 0.48 GiB |
| KDA | manual | 99 ms | 0.82 GiB |
| KDA | chunked autograd | 113 ms | 1.67 GiB |

In Budgie 1's stage-4 run (3 × V100) a training step took 8.25 s with Gated DeltaNet and 8.50 s with KDA, both fused.
