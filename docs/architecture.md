# Architecture

All numbers are the defaults of `BudgieConfig()` unless stated. Everything is configurable; see the
[configuration reference](#configuration-reference).

![Budgie structure](structure.svg)

The diagram is generated from `config.json` by `docs/make_structure_diagram.py` (standard library only); re-run it
after changing the defaults. `docs/structure.svg` is drawn with `--lin-rule kda`, the branch rule Budgie 1 trains with
since 2026-12-05; without the flag the script draws the rule in `config.json` (Gated DeltaNet).

## Layout of the stack

A **block** is a sequence of layer kinds, `block_pattern = (S, D2-4, D4-16, D16-64, D4-16, D2-4, S, SUM, D32-128,
D64-256, G_shared)`, and the model is `num_blocks` blocks (8 → 80 layers; `num_hidden_layers` counts the entries other than `SUM` and cannot be
set). `SUM` is not a layer: it marks where the linear branch is added back.

| Kind | Window | Dilation | Reach | Rotary | KV heads | Conv kernel |
|---|---|---|---|---|---|---|
| `S` local | 2048 | 1 | 2k | yes | 4 | 2 |
| `D2-4` dilated | 2048 | 2 | 4k | yes | 4 | 2 |
| `D4-16` dilated | 4096 | 4 | 16k | yes | 4 | 4 |
| `D16-64` dilated | 16384 | 4 | 64k | yes | 2 | 4 |
| `D32-128` dilated | 32768 | 4 | 128k | yes | 2 | 4 |
| `D64-256` dilated | 65536 | 4 | 256k | yes | 1 | 4 |
| `G_shared` global | all | 1 | all | no | 4 | 4 |

The names give window and reach in k tokens (`D16-64`: window 16k, reach 64k). There is one global layer per block:
past 256k only the global layers and the linear branch see anything, and the cost of a long context is mostly theirs
(at 1M tokens a dense global layer averages 512k keys per query, the widest windowed layer 64k); in every second
block the global layer is compressed + selected instead (see [below](#compressed--selected-global-layers)). Up to 128k, `D32-128` and
`D64-256` both see the whole prefix at stride 4; they differ only beyond 128k. The short kinds come in mirrored pairs around
`D16-64` (`S D2-4 D4-16 … D4-16 D2-4 S`), so each block sees its recent context at several strides twice. Up to
2026-11-03 the default was 12 layers per block at hidden size 1024, with two global kinds (`G_shared`, `G`) and the
extra kinds `N`, `D1-2`, `D1-4` and `D128-256`; from 2026-11-04 to 2026-11-06 it was 8 layers per block
(`S D4-16 D16-64 D4-16 D2-4 SUM D32-128 D64-256 G_shared`) at hidden size 1472. Configurations saved then carry their
own `attention_types` and load unchanged.

Rotary uses `rope_theta = 5e5`, so its slowest dimension turns once in ~2.6M tokens, beyond any rotary layer's
reach (256k).

The rotary angle `position × inv_freq` is computed in fp64 and reduced mod 2π before it is cast to fp32, 65,536
positions at a time. The rounding error of a plain fp32 product grows with the absolute position, not with the
distance q − k: the worst dimension is off by 0.008 rad at 256k and 0.031 rad at 1M, in q and k independently.
Reducing in fp64 makes the angles exact (to fp32 output rounding) at any position. fp16 cannot hold positions at all
(it is exact only up to 2,048 and overflows at 65,504).

A query at position *i* in a dilated layer sees *i, i−d, i−2d, …* (*window* tokens). Dilation is implemented
by dealing the tokens into *d* interleaved sequences, each an ordinary windowed problem, so a dilated layer
costs the same as a local one. The global layers have no positional encoding, and the whole model relies on the local layers'
rotary positions and convolutions for order. `attention_types` redefines the kinds, and `block_pattern` can use
any letters defined there.

Every layer is

```
x = x + attention(rms_norm(x))
x = x + ffn(rms_norm(x))
```

with the residual stream kept in fp32 (`fp32_residual`) and a final RMSNorm before the head.

## Attention

* Q reads a depthwise **causal convolution** of the normed input; K and V read a second one. The kernel is
  2–4 taps (per kind). The convolution runs on the whole sequence before the tokens are dealt out for dilation, so a
  dilated layer's keys each summarise `conv` consecutive tokens; with `conv` ≥ `dilation` (4 and 4 in every default
  `D` kind) the strided keys together cover every token. The global layers also use 4 taps: they have no rotary
  positions, so the convolution is their only direct signal of local order, and each key and query summarises a short
  phrase rather than one token. With `causal-conv1d` installed and on CUDA the convolution uses its kernel (wrapped as a
  `torch.library` custom op so `torch.compile` does not break on it); otherwise `F.conv1d`.
* **QK-norm**: queries and keys are RMS-normalised per head over `head_dim`, with a learned scale, before rotary.
* **Global logit scale** (`global_logit_scale`, off by default): past a trained length L, the global layers' queries
  are multiplied by ln(p + 1) / ln L at absolute position p (Scalable-Softmax), which sharpens a softmax over more keys
  than training saw. It is exactly 1 below L (1.056 at 2L, 1.111 at 4L for L = 262,144), so it changes nothing inside
  the trained length, and it is applied the same way in the ordinary forward, the chunked long-sequence path and
  graph-replayed decoding. `BudgieModel.set_global_logit_scale` sets it on a built model.
* **Sinks**: one learned logit per head acts as an extra softmax slot with a zero value, so a head can attend to
  "nothing". On CUDA the sink is merged with the memory-efficient kernel's own sliding-window mode; elsewhere it
  is an extra key column. Merging means rescaling the kernel's output by `exp(lse − logaddexp(lse, sink))` and, in
  backward, a gradient for the sink; with Triton on CUDA both run as one kernel each way (`sink_fused.py`, equal to
  the eager maths up to fp32 rounding; `BUDGIE_SINK_FUSED=0` for the eager path). The window attention itself can run on
  the aten memory-efficient kernel (default), xformers (`attention`) or FlashAttention 2 (`flash`, Sm80+).
* **Grouped-query attention**: `kv_heads` per kind. K/V are expanded to the full head count before SDPA
  (`enable_gqa` falls back to the slow math kernel on some GPUs).
* **KV sharing** (`kv_share`): a map from a *reader* layer to an earlier *owner* layer of the same kind. A reader
  keeps its own Q projection, output projection and FFN, and has no K/V projection, K/V convolution, K/V norm or
  cache. The default makes every second block read the previous block's K/V in the kinds of `SHARED_KINDS`
  (`D32-128`, `D64-256`, `G_shared`); other kinds, here `S`, `D2-4`, `D4-16` and `D16-64`, keep their own. With
  the default layout that is 4 of the 8 global layers holding K/V. `{}` turns it off.

## Compressed + selected global layers

`sparse_global = {"every": 2, "compress": 64, "select": 16, "group": 16, "local": 128}` (None = off) makes the global
layers of every `every`-th block (2nd, 4th, …, the layers that already read the previous block's K/V) compressed +
selected instead of dense, after DeepSeek's NSA. A query at position *t*, in query group *G* = ⌊*t* / `group`⌋, attends
in **one softmax** (with the sink) over:

* **compressed**: every block of `compress` keys that ends before its group starts, pooled into one key and one
  value. The pooling weights are a softmax over the block of *k* · `pool_score[h]` (one learned vector per K/V head,
  zero at the start = the mean); the pooled key is rescaled to the weighted mean RMS of the keys it pools, so it scores
  on the same scale as a single key;
* **selected**: every key of the `select` blocks with the highest score, where a block's score is the softmax over
  the compressed blocks summed over all heads and over the queries of the **previous** group. Only blocks that end
  before the local window are candidates;
* **local**: the last `local` tokens up to and including *t*.

Selection is made by earlier queries only, so the layer is causal and cached decoding reproduces a full forward
exactly. The selection needs no extra loss: the compressed attention is trained by the language-model loss, and the
blocks it attends to are what gets selected (top-k itself has no gradient). Per query that is *t*/64 + 1024 + 144
keys, ~17k at 1M versus ~512k for a dense global layer. Scores are materialized a bounded number of query groups at a
time (`sparse.BUDGET`), checkpointed when grad is on, so no custom kernel is needed; at short lengths (1–4k) such a
layer costs about as much as a dense one. The long-sequence mode pools K/V once per sequence and computes the 16
queries before each chunk for its first selection. The decode cache keeps each layer's selection state
(`BudgieCache.sparse_state`); models with these layers decode on the eager path, not through CUDA graphs. `sparse.py`
holds the code; `tests/test_sparse.py` checks it against a token-by-token fp64 reference. A config.json written
before `sparse_global` existed loads with it off. `BUDGIE_SPARSE_BUDGET` overrides `sparse.BUDGET`; with grad on,
batches of query groups are checkpointed whenever more than one is needed, so a budget that covers the whole sequence
saves the recompute at the cost of that memory.

With the `sparse_flex` kernel, a forward from position 0 with no padding (training, eval) runs the same attention
through **FlexAttention** (`flex_sparse_attention`): the selection is computed exactly as above, then one fused kernel
attends over `[exact keys | pooled keys | sink]`, with the selection, the local window, the visible pooled blocks and
the sink expressed as a block-sparse mask built tile by tile (`FLEX_BLOCK` = 128), so no scores are materialised. The
sink's gradient comes from a small `autograd.Function` (`_SinkGrad`) rather than through `score_mod`. On the CPU,
where FlexAttention has no backward, `dense_flex` computes the same masked attention densely (the tests use it).

The token gathers of the PyTorch path are a `torch.library` custom op, and inside a compiled decoder layer its score
chunks run as a separately compiled function (`BUDGIE_SPARSE_GATHER_OP`, `BUDGIE_SPARSE_SEPARATE_COMPILE`, both on by
default): fused into the layer's graph, they made inductor (torch 2.13) fail and leave the layer eager.

## Feed-forward

A depthwise causal convolution (`ffn_conv_kernel`), then `n + 1` bias-free linear layers
`d → w₁ → … → wₙ → d`, where `intermediate_size = [w₁ … wₙ]`. The default `[1280, 1280, 1280]` at `d = 1024`
gives four matrices. Activations: SiLU after each hidden layer except the middle one (`n // 2`), which uses the
**centred dSiLU**: the derivative of SiLU, shifted so that it is exactly 0 at 0 (its zero crossing at x ≈ −1.278 is
moved to the origin). Its range is (−0.0998, 1.0998).

`intermediate_size` may also be a list of such lists (one per block, or one per layer) to vary the FFN with depth.

## Embeddings and output

* **Adaptive input.** Token ids are mapped to a frequency rank by the buffer `embed.rank_of`, then embedded by
  cluster at the cutoffs `adaptive_cutoffs` (16384, 32768, 40000), each cluster `adaptive_div` (2) times narrower than the
  one before: ranks below 16384 get width *d*, ranks 16384–32767 *d/2*, 32768–39999 *d/4*, the last 2000 *d/8*, the narrower ones
  projected up by a Linear. The first cluster holds about
  94% of the tokens in text, so only rare tokens use the narrow table. **`rank_of` is the identity until `model.model.embed.set_vocab_order(order)` is called** (with the
  token ids sorted most frequent first); trained checkpoints carry it. It has to match the tokenizer and the data
  the model was trained on.
* **Hashed n-grams.** For each order in `ngram_orders` (2, 3) the previous n tokens are hashed by `ngram_heads` (2)
  independent hash functions, each owning its slice of a table of `ngram_buckets` (262,144) narrow rows
  (`ngram_dim` = 128). The heads' rows are concatenated and projected up to *d*. This is added to the token
  embedding. The cache keeps the last `max(order) − 1` ids so decoding matches a full forward.
* **Output head.** An adaptive softmax tied to the input tables: the first cluster's tokens are scored against its
  embedding rows plus one logit per tail cluster (`head.cluster_vectors`), and tail tokens are scored inside their
  cluster through the same projection used on the input side. Logits are soft-capped at `logit_softcap` (50).
  `adaptive_cutoffs=[]` gives an ordinary tied full softmax. The loss is computed in checkpointed chunks of 2048
  tokens, so full-vocabulary logits are never materialised for a whole batch.

## Linear branch

With a `SUM` in `block_pattern`, each block has one linear-attention branch that reads the residual stream at the start
of the block (own RMSNorm and causal convolution), runs in parallel with the block's local layers and adds a gated
output at the `SUM`, just before the layer that follows it (`SUM` is not a layer). Each branch has `lin_heads` (32)
heads of `lin_head_dim` (128), `q` and `k` are L2-normalised, and every head keeps a `dk × dv` state in fp32 that is
reset at every `<bos>`. `lin_rule` picks the state update.

**`"gated_delta"` (default): Gated DeltaNet** (Yang, Kautz and Hatamizadeh, 2025). Per head and token:

```
S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ    =  α_t S_{t−1} + β_t k_t (v_t − α_t S_{t−1}ᵀ k_t)ᵀ
o_t = q_tᵀ S_t
α_t = exp(−λ_t),   λ_t = λ_h · softplus(a_t + dt_bias_h) / ln 2,   a_t = a_proj(u_t)
β_t = sigmoid(b_proj(u_t))
```

Writing `v_t` at key `k_t` first removes what the state already returns for `k_t` (the delta rule), so a new value
replaces the old one at that key instead of piling on top of it; that, not the decay, is what keeps a fixed-size state
from blurring over long contexts. `β_t` is how strongly a token is written and `α_t` how much of the state survives it,
both learned per token. `λ_h = ln 2 / half_life` is the head's starting decay: half-lives are spread log-uniformly
over `lin_half_life_range` (1024 … 1,048,576 tokens) and staggered from block to block; `a_proj` and `dt_bias` start at
zero, so every head starts exactly at its half-life and learns to shorten or lengthen it. With |k| = 1 and β ≤ 1 each
step is a contraction plus a bounded write, so the state needs no normalisation.

`gated_delta_chunked` evaluates this `lin_chunk` (128) tokens at a time in the WY form: within a chunk the writes solve
one unit lower-triangular system per head (`torch.linalg.solve_triangular`), everything that does not depend on the
incoming state is computed for all chunks at once, and only `S ← M S + N` (a `dk × dk` by `dk × dv` product per
chunk) runs chunk after chunk. Cost and memory per chunk grow with `lin_chunk²`. `gated_delta_reference` is the
token-by-token fp64 oracle.

**`"kda"`: Kimi Delta Attention** (Kimi Linear, 2025; added 2026-12-05). Gated DeltaNet with the decay per key channel
instead of per head: `λ_t` is a vector over the `dk` channels and `α_t = exp(−λ_t)` a diagonal, so each row of the
state (each key channel) forgets at its own rate:

```
S_t = Diag(α_t) S_{t−1} + β_t k_t (v_t − k_tᵀ Diag(α_t) S_{t−1})ᵀ
o_t = q_tᵀ S_t
λ_t = min(λ_h · softplus(a_proj(u_t) + dt_bias_h + a_up(a_down(u_t))) / ln 2,  KDA_LAM_MAX)     [per head and channel]
```

`a_down` (d → `lin_gate_rank`, 64, no bias) and `a_up` (rank → `lin_heads × lin_head_dim`, with bias) are the
low-rank per-channel term, added to the head's own gate input before the softplus; `a_proj`, `b_proj`, `dt_bias` and
`β_t` are Gated DeltaNet's. At the default shape that is 331,776 more parameters per block. `a_up` (weight and bias)
starts at zero, so every channel starts at its head's decay, and with `a_up = 0` KDA is exactly Gated DeltaNet. A
trained Gated DeltaNet checkpoint therefore converts function-preservingly: `a_down` gets a fresh normal init and `a_up`
zeros. The conversion script is not part of this repository (`gdn_v100/kda/convert_kda.py` in the training directory
next to it); it adds those tensors and sets `lin_rule` and `lin_gate_rank` in `config.json`. Budgie 1's stage-4 run was
converted this way at step 14,500, and its eval NLL stayed continuous (2.2040 at step 14,500, 2.2004 at 16,000).

`λ` is capped at `KDA_LAM_MAX = 1.25` per token and channel (`retention.py`). The chunked form (`kda_chunked`,
`_kda_chunk_terms`) is Gated DeltaNet's with the scalar decays turned into diagonals; the one new piece is the pairwise
decay `e^{g_i − g_j}` (`g` the within-chunk cumulative log decay, per channel) inside `q_i · k_j` and `k_i · k_j`, which
no longer factors out of the dot product. It is folded into the operands relative to the chunk's middle token `m`:
`(q_i e^{g_i − g_m}) · (k_j e^{g_m − g_j})`. Each factor can exceed 1, but with the cap no factor passes
`e^{1.25 · 128 / 2} = e^80` at chunk 128, inside fp32 (`e^88`), so these two products always run in fp32 or wider. The
cap is about 4× the largest per-token decay measured in the stage-4 Gated DeltaNet before conversion (0.30), so it did
not change the converted model. `kda_reference` is the token-by-token fp64 oracle. KDA has no fla path.

**`"retention"`: fixed-decay retention** (RetNet-style), the branch before 2026-11-04. Per head, with a fixed decay
`γ = exp(−ln 2 / half_life)`:

```
S_t = γ S_{t−1} + (1 − γ) k_t v_tᵀ
o_t = q_tᵀ S_t / (1 − γ^n)                n = tokens since the document start
```

A `config.json` with a branch but no `lin_rule` key was written before the field existed and loads as `"retention"`.

All three rules then RMS-normalise each head's output with a learned gain, multiply it by a per-token per-head sigmoid if
`lin_head_gate`, project it back to *d* and scale it by a learned vector `g` (initially `lin_gate_init = 0.05`).
Without a `SUM` the model has no branch modules and `config.json` carries no `lin_*` keys. A `config.json` from before
`SUM` (with `linear_branch`) loads as `"before_G"` = a `SUM` before the first `G`, anything else = no branch.

### Computing the branch

All paths give the same results up to rounding; which one runs is chosen per call:

| Path | Rules | When | What it is |
|---|---|---|---|
| chunked PyTorch | all | default | `gated_delta_chunked` / `kda_chunked` / `retention_chunked`, differentiated by autograd |
| fla | Gated DeltaNet | `gated_delta` kernel on ([README](../README.md#optional-fused-kernels)), no cache, no padding | flash-linear-attention's `chunk_gated_delta_rule`, every document one variable-length sequence (`gated_delta_fla`) |
| manual | Gated DeltaNet, KDA | `BUDGIE_BRANCH_MANUAL=1`, CUDA, no cache, no padding | `gated_delta_manual.py` / `kda_manual.py`: the chunks as one `autograd.Function` with a hand-written backward; takes precedence over fla |
| fused | Gated DeltaNet, KDA | manual, plus `BUDGIE_BRANCH_FUSED=1` | fused CUDA kernels (`fused/gdn`, `fused/kda`), built on first use |

The **manual** path keeps only the raw q, k, v projections (fp16 in training), λ, β, the document positions,
`X = [Uv | W]` and the state entering each chunk; the L2 normalisation of q and k happens inside, and the backward
recomputes the state-independent chunk terms and applies the derivation written out in each file's docstring, instead
of autograd walking the ~40 recorded ops of the chunked form. Only the state recurrences, `S ← M S + N` forward and
`dS ← Mᵀ dS + Q_effᵀ dO` backward, run chunk after chunk. For KDA the λ cap is applied outside the `Function`.

The **fused** kernels live in [`fused/`](../fused/README.md): `fused/gdn` (Gated DeltaNet) and `fused/kda` (KDA), each a
CUDA source, a `fused.py` with the `autograd.Function` around it, and fp64 tests. They are loaded by path at first use
(a development copy at `../gdn_v100/fused` or `../gdn_v100/kda/fused` next to the package directory takes precedence),
and the first load compiles the library with `torch.utils.cpp_extension` if it is missing (nvcc needed, a few minutes).
They are optional and off by default; with `BUDGIE_BRANCH_FUSED` unset nothing is loaded or built. With it set, the
library must build or load, and each call they do not cover (the remainder chunk, chunks other than 128 tokens, heads
other than 128 dims, non-fp16 inputs, unaligned views, the CPU) falls back to the manual path. For KDA there is also a
fused gate: the kernel takes the gate's parts (`kda_manual.KDAGate`) and computes λ itself.

Environment switches, all read at import:

| Variable | Default | Effect |
|---|---|---|
| `BUDGIE_BRANCH_MANUAL` | `0` | `1`: the manual path (above) |
| `BUDGIE_BRANCH_FUSED` | `0` | `1`: the fused CUDA kernels inside the manual path, where they apply |
| `BUDGIE_BRANCH_INV` | `0` | `1`: the manual path computes `(I + A)⁻¹` once per chunk by one triangular solve and uses matmuls for `X` and the backward, saving the `L × L` inverse for backward |
| `BUDGIE_BRANCH_SCAN` | unset | `triton`: the chunk-to-chunk state recurrences of the manual path as one Triton kernel (`state_scan.py`, fp32) instead of a loop of batched matmuls |
| `BUDGIE_BRANCH_MM` | unset | `fp16` or `bf16`: the chunk matmuls take operands in that dtype (fp32 accumulation, fp32 result); decays, masks, the triangular solve and the state recurrence stay fp32. Meant for the V100, where fp32 matmuls miss the tensor cores |
| `BUDGIE_BRANCH_COMPILE` | `0` | `1`: the chunk terms (and the manual path's pieces) through `torch.compile`; the state scans stay between the compiled graphs |

Measured on an RTX 3060, one branch forward + backward at the stage-4 shape (4,096 tokens, 32 heads × 128), compiled:

| Rule | Path | Time | Memory held |
|---|---|---|---|
| Gated DeltaNet | fused | 57.5 ms | 0.45 GiB |
| KDA | fused | 70.9 ms | 0.48 GiB |
| KDA | manual | 99 ms | — |
| KDA | autograd | 113 ms | 1.67 GiB |

Against an fp64 reference, the fused KDA branch's worst parameter-gradient relative error was 4.7e-3, the same as the
manual path's. In the 3 × V100 training run a step took 8.25 s with Gated DeltaNet and 8.50 s with KDA. The fused
kernels and the tests of the manual and fused paths (fp64 references) live in the development directory next to this
repository, not here.

## Image input

Off unless `vision_config` is set (`BudgieForCausalLM.add_vision()` sets it on a built model; `vision.py`,
`processing_budgie.py`). Sizing follows Qwen3-VL / Qwen3.5: native aspect ratio and resolution, 32 × 32 px per token.
The tower is Budgie's own and is trained from scratch: Budgie 1 pretrains it alone as a masked autoencoder, then
with the language model (the README's [Images](../README.md#images) section). `docs/vision.svg`, drawn from
`DEFAULT_VISION_CONFIG` by `docs/make_vision_diagram.py`, shows the path from pixels to tokens.

![Budgie image input](vision.svg)

* **Sizing.** `BudgieProcessor` rounds each side to whole 32-px tokens and scales the image, aspect ratio kept, into
  `min_image_tokens`..`max_image_tokens` (64..8192; 4096 until 2026-11-13) tokens in all (Qwen's `smart_resize`;
  aspect ratio at most 200:1). 1920 × 1080 → 34 × 60 tokens (full resolution); 3840 × 2160 → 68 × 120 (full
  resolution, 8,160 tokens); 1080 × 2400 phone → 67 × 30; a 40 × 40 icon → 8 × 8 (scaled up).
* **Patches.** The image is a row-major list of 16 × 16 × 3 patches in [−1, 1] (`pixel_values` [images,
  max_patches, 768], padded; `pixel_attention_mask`; `spatial_shapes` = patch rows and columns).
* **Conv stem** (`stem`, after Xiao et al. 2021, "Early convolutions help transformers see better"). The patches
  are put back together into the image, which goes through log2(`patch_size`) = 4 separable stride-2 stages: a
  `conv` × `conv` depthwise conv at the current resolution, a 2 × 2 space-to-depth, a Linear to the stage's width
  (`stem` = [64, 128, 256], then `hidden_size`), RMSNorm + SiLU except after the last. Each patch's vector sees the
  pixels around its patch, not just its own 16 × 16. `stem: None` gives a plain Linear patch embedding.
* **Tower (`BudgieViT`).** `vision_config["tower"]`: `num_hidden_layers` layers of width `hidden_size`, each
  `x += attn(RMSNorm(x))`, `x += ffn(RMSNorm(x))`, then a final RMSNorm. The patches of all images are packed into
  one sequence, so padding costs nothing. Attention has `num_attention_heads` × `head_dim`, QK-norm and **2-D rotary
  positions** (half of each head's dimensions rotate with the patch row, half with the column, so the score between
  two patches depends only on their offset and any grid works without a position table). As in the text model, Q
  and K/V each read their own depthwise conv of the input and the FFN starts with one, but made 2-D and not causal:
  `conv` × `conv` (3 × 3) over the image's patch grid, zero at the image's edge, so images never mix. They give the
  tower locality from the start and carry information across window edges. Every conv starts as the identity. The
  2-D convs run on the causal-conv1d CUDA kernel: each kernel row is a centred 1-D conv along the image rows (all k
  in one call), summed with a row shift (`depthwise_conv2d`); on the CPU, without causal-conv1d, or where the kernel
  cannot take the channel count (the stem's first conv, on 3 channels) one grouped `conv2d` runs instead. A layer's Q and K/V convs share one scatter into
  the grid, one kernel call per run of same-shape images and one gather back (`packed_convs`). The FFN is the text model's deep FFN `d → w₁ → … → wₙ
  → d` (`intermediate_size`; SiLU, centred dSiLU in the middle). `tower.gradient_checkpointing = True` recomputes the
  stem and each layer in the backward pass.
* **Tower attention.** Two kinds of layer:
  * **Windowed** (most layers): the grid is cut into aligned `window` × `window`-patch squares (16 × 16; the last
    row and column padded) and each patch attends exactly to its own square. One batched SDPA over every square of
    every image; with xformers or FlashAttention on (`block_attention`), the windows are laid end to end with no
    padding instead and attended in one call with a block-diagonal mask, Q, K and V being made directly in that
    window order (`Layout.window_packing`).
  * **Global** (every `global_every`-th layer: 4, 8 and 12 of the default 12). An image of at most `dense_max_patches`
    (1,536) patches gets full attention. Above that, **compressed + selected attention**, the 2-D, bidirectional
    form of the text model's `sparse_global`: the grid is cut into `compress` × `compress`-patch blocks (4 × 4), and
    each block's 16 queries attend in one softmax over (a) every block of the image pooled into one key and value
    (the same learned pooling as `sparse.py`, `pool_score` [heads, head_dim], zero = the mean; keys pooled before
    rotary and rotated at the block's centre), (b) the `select` (16) blocks with the highest compressed attention
    summed over the group's queries and heads, every patch exactly (blocks of the group's own window are not
    candidates), and (c) the patches of the group's own window exactly. No lag is needed: nothing in an image is
    hidden from its queries. A 4,096-token image (16,384 patches) sees ~1,024 + 256 + 256 keys per query instead of
    16,384; the tower's attention at that size is ~0.6 TFLOP instead of ~17.6 with full attention in every layer.
    Scores are materialized a bounded number of groups at a time (`sparse.BUDGET`), checkpointed with grad on, so no
    custom kernel is needed. With the `vision_flex` kernel the same attention runs through FlexAttention instead
    (`flex_sparse_attention_2d`): the image is read in window order, so groups, selected blocks and windows are runs
    of positions and one block-sparse mask over `[exact keys | pooled keys]` expresses them; the selection is computed
    exactly as above, and the length is padded to a few sizes (`flex_length`) so compiled kernels are reused. Consecutive
    dense images with the same number of patches go through one batched SDPA (or one `block_attention` call), and the
    packed sequence is cut with one `split` (a per-image slice would allocate a full-size gradient buffer in the
    backward pass for every image: quadratic in the image count, 30% of a 256-image step before this was batched).
* **Bigger images than trained (`rope_extension`).** `vision_config["tower"]["rope_extension"]` (None by default)
  stretches the 2-D rotary positions with the text model's `RotaryEmbedding` over each axis's `head_dim / 2`
  dimensions: `{"type": "linear", "factor": s}` or `{"type": "yarn", "factor": s, "original_max_position_embeddings":
  patches along one axis, "beta_fast", "beta_slow"}`, optionally `"attention_factor"`. Only the global layers use it: a
  windowed layer never sees an offset past `window − 1`. With None the angles are bit-identical to before. A tower
  config without the key (written before 2026-11-13) loads with it None.
* **Masked patches (`keep`).** `BudgieViT(..., keep=bool [all patches])` runs only the kept patches, for masked image
  modelling: `Layout` renumbers them (rotary positions, windows holding only their kept patches, cut to the fullest
  window's count), each 2-D conv scatters them into the full grid with zeros for the dropped patches, convolves and
  gathers them back, the dropped patches' pixels are zeroed before the stem, and the global layers attend among each
  image's kept patches. So a kept patch's output never depends on a dropped patch's pixels. Images must be at most
  `dense_max_patches` patches (compressed + selected attention needs the full grid), unless a trainer sets
  `tower.masked_dense_global = True`: then, with `keep`, the global layers attend in full among the kept patches of an
  image of any size. The convolutions and the stem still run on the full grid, so dropping 75% of the patches saves
  most, not all, of the work. `Layout` builds its index tensors on the host and copies them over without waiting for
  the GPU.
* **Pixel shuffle.** Each 2 × 2 square of patch outputs is concatenated into one vector of 4 × the tower width.
* **Projector.** LayerNorm → Linear(4 × tower width, *d*) → GELU → Linear(*d*, *d*).
* **Compute dtype and compiling.** A trainer may set `compute_dtype` on `BudgieVision` (`model.model.vision`): tower and projector then run
  under `torch.autocast` to that dtype, the fp32 weights staying the masters; the attention runs in the dtype autocast
  gives Q, K and V. `compile()` compiles the per-patch parts of every tower layer, the final norm, the 2-D conv block,
  the stem's full-resolution part and the projector, with dynamic shapes; the per-layout parts (conv scatter / gather,
  global-attention grouping, the attention kernels) stay eager.
* **Init.** As the rest of Budgie: Linear weights N(0, `initializer_range`), zero biases, unit norms.
* **In the sequence.** An image of `rows` × `cols` tokens is `<|image_start|>`, then for each row `cols` × `<|image|>`
  and one `<|image_row|>`, then `<|image_end|>` (ids 19, 18, 21, 20; reserved ids that no training shard contains).
  The row tokens are ordinary learned embeddings that mark where each row ends, so the model knows the width of the
  grid it is reading (LM positions stay 1-D). After the token embedding the `<|image|>` positions are overwritten with
  the projected features, image after image, row-major. Labels equal to any of the four image ids are ignored. A
  forward whose ids have no `<|image|>` (a decode step) ignores the image inputs, so `generate()` can pass them every step.

## Document masking

`forward(..., document_starts=...)` (`[B, T]` bool, True at the first token of each packed document) makes every
document of a row compute exactly what it computes alone. `documents.positions` turns the starts into `sample_pos`,
each token's 1-based position in its document, and every token-mixing part reads it:

| Part | What it does at a document start |
|---|---|
| attention (every kind) | attends within the document only |
| causal convs (Q, K/V, FFN, branch) | taps that reach back past the start read zero |
| n-gram input | history from before the start is the pad id |
| linear branch | its state restarts, as at `<bos>` |
| RoPE | `position_ids` default to `sample_pos - 1`, counting from 0 |

Attention is not given a mask. The documents are cut out of the rows, zero-padded at their end to a length bucket
(`documents.bucket`: rounded up to 1/8 of the length's power of two, so at most 12.5% padding) and stacked. Each
bucket then runs the layer's ordinary attention (`AttentionPattern.attend`, or `sparse_attention` from position 0)
as one batch of sequences. The padding comes after every real token of its document, and nothing causal reads
ahead, so the result is exact and no new kernel is needed. The cost is one attention call per bucket and layer. The
call sits in a `torch.compiler.disable` method, so compiled layers break around it instead of recompiling for every
new set of documents. In long-context mode, the chunked attention half does the same per bucket
(`chunked.DocumentAttentionHalf`); the FFN half only needs the masked conv.

The masked causal convs run on causal-conv1d's kernel with `seq_idx` (each token's document index), so no tap
crosses a document start, when the kernel is usable (CUDA, width 2–4, matching dtypes); otherwise, or with
`BUDGIE_DOC_CONV_KERNEL=0`, a PyTorch path of shifted and masked copies, which keeps every copy for backward.

Document starts are read back to the host once per forward (`documents.segments`, cached for that tensor). A call
whose starts mark nothing after position 0 is an ordinary forward. Rows with no start after 0 are simply one
document of length T and are batched together without a copy.

## Training hooks

Settings a trainer uses; none is saved in a checkpoint.

* **Per-sequence loss.** `BudgieForCausalLM.forward(..., labels=..., loss_reduction="sequence")` returns each row's
  summed next-token NLL, `[batch]`, with gradients (preference training such as DPO), instead of the mean. It goes
  through the chunked loss, each chunk recomputed in backward; with the fused `loss` kernel and rows of at least
  `head.fused_sequence_min_tokens` tokens (None by default: never), each row runs through Liger's fused linear cross
  entropy in a reentrant checkpoint, so the vocabulary logits never exist and one row's gradient buffers are alive at
  a time.
* **The branch on another GPU.** `model.model.branch_device` runs the retention branches on a second GPU alongside
  each block's local layers (forwards without a cache); `branch_remote_blocks` limits that to some blocks (None:
  all). Their weights are copied there once per optimizer step as leaves whose gradients accumulate over the
  micro-batches, and `retention.flush_remote_grads()` adds those gradients to the parameters once per step, before the
  all-reduce (`BUDGIE_BRANCH_WEIGHT_CACHE=0`: a differentiable copy of every weight on every call, as before).
* **Compiling the layer halves.** In long-context mode, `set_long_context_mode(..., compile_halves=...)` may be given
  a dict of `torch.compile` arguments (for example `{"mode": ...}`) instead of `True`.

## Cache

`BudgieCache` holds, per layer, the keys and values that a later query can still see (`(window − 1) · dilation`
past tokens; everything for a global layer; nothing for a KV-sharing reader) and the states of the causal convolutions (Q, FFN,
K/V, and the branch's). The linear branch's fp32 state lives in the layer that follows the block's `SUM`; `last_doc_pos` tracks
the position within the current document. A `BudgieCache` is created automatically; a generic `DynamicCache` is not
accepted.

## Configuration reference

| Field | Default | Meaning |
|---|---|---|
| `vocab_size` | 42000 | must match the tokenizer |
| `hidden_size` | 1024 | *d* (need not equal heads × head_dim; by default the query heads are 8 × 128 = 1024) |
| `block_pattern` | `S D2-4 D4-16 D16-64 D4-16 D2-4 S SUM D32-128 D64-256 G_shared` | layer kinds of one block, plus at most one `SUM` (the linear branch; not last) |
| `num_blocks` | 8 | blocks in the stack |
| `attention_types` | see above | per kind: `window`, `dilation`, `conv`, `rope`, `kv_heads` |
| `num_attention_heads`, `head_dim` | 8, 128 | `kv_heads` of every kind must divide the head count |
| `kv_share` | every 2nd block reads the one before | reader layer → owner layer |
| `qk_norm`, `attention_sinks` | true, true | |
| `intermediate_size` | `[1280, 1280, 1280]` | FFN hidden widths (int, list, or list of lists) |
| `ffn_hidden_layers` | 3 | used when `intermediate_size` is an int |
| `ffn_conv_kernel` | 4 | |
| `ngram_orders`, `ngram_buckets`, `ngram_dim`, `ngram_heads` | (2, 3), 262144, 196, 2 | hashed n-gram input (`ngram_dim=None` = d/8) |
| `adaptive_cutoffs`, `adaptive_div` | (16384, 32768, 40000), 2 | frequency clusters and width ratio; `[]` = full softmax |
| `logit_softcap` | 50.0 | 0/None disables |
| `lin_rule` | `"gated_delta"` | branch state update: `"gated_delta"` (Gated DeltaNet), `"kda"` (Kimi Delta Attention, per-channel decay) or `"retention"` (fixed decay); `"retention"` when a `config.json` with a branch has no such key |
| `lin_gate_rank` | 64 | rank of KDA's per-channel decay term (`a_down`, `a_up`); written to `config.json` only when `lin_rule` is `"kda"` |
| `lin_heads`, `lin_head_dim`, `lin_conv_kernel`, `lin_chunk` | 32, 128, 4, 128 | branch shape (`lin_chunk` 128: the least memory and time per token for Gated DeltaNet; chunk-terms memory grows with it) |
| `lin_base_heads` | none | set when a trained branch was widened: its first `lin_base_heads` heads keep their original half-lives and the other heads take the positions in between (`retention.branch_half_lives`). Omitted from `config.json` when none |
| `lin_half_life_range`, `lin_gate_init`, `lin_head_gate` | (1024, 1048576), 0.05, true | branch half-lives (the starting decays for `"gated_delta"` and `"kda"`, fixed for `"retention"`) and gating |
| `rms_norm_eps`, `rope_theta` | 1e-5, 500000 | |
| `max_position_embeddings` | 1048576 | not enforced; rotary has no table |
| `rope_extension` | none | `{"type": "yarn" or "linear", "factor": s, ...}` stretches the rotary positions for a longer context (`rotary.py`); Budgie 1 uses YaRN ×8 over 128k (to 1M) from stage 8's first 128k step |
| `sparse_global` | `{"every": 2, "compress": 64, "select": 16, "group": 16, "local": 128}` | compressed + selected global layers in every `every`-th block ([above](#compressed--selected-global-layers)); `None` = all dense |
| `global_logit_scale` | none | `{"type": "log", "trained_length": L}`: the global layers' queries × max(1, ln(p + 1) / ln L) at position p (Scalable-Softmax); exactly 1 below L |
| `vision_config` | none | image input ([above](#image-input)): `tower` (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `head_dim`, `intermediate_size`, `patch_size`, `num_channels`, `rope_theta`, `rms_norm_eps`, `window`, `global_every`, `compress`, `select`, `dense_max_patches`, `conv`, `stem`, `rope_extension`), `pixel_shuffle`, `min_image_tokens` / `max_image_tokens` (64 / 8192), `image_token_id` / `image_start_id` / `image_end_id` / `image_row_id`; `DEFAULT_VISION_CONFIG` is the default. Omitted from `config.json` when none |
| `fp32_residual` | true | residual stream in fp32 |
| `initializer_range` | 0.025 | |
| `tie_word_embeddings` | true | the head always reuses the input tables |

Invalid combinations (unknown layer kinds, heads not divisible by `kv_heads`, unsorted `adaptive_cutoffs`, a
`kv_share` owner that is not an earlier layer of the same kind, …) raise `ValueError` at construction.
