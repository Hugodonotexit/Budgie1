# Budgie 1

Budgie is a decoder-only language model built from **windowed, dilated and global attention layers**, with
depthwise causal convolutions in front of every attention and feed-forward block, a deeper-than-usual FFN,
hashed n-gram input embeddings and an adaptive-softmax output head. This repository holds the model code,
the tokenizer and the chat template in Hugging Face format.

**This repository is the model framework only**: modelling code, configuration, tokenizer and tests. It has no
weights, training code or data. The project was discontinued before any model was published (see the status note below).

The default configuration (`BudgieConfig()`) is 8 blocks of 10 layers (80 layers), hidden size 1024, 8 heads of
128 dims, **0.97 B parameters** (0.83 B with the linear branch off), vocabulary 42,000, positions up to 1M. Image input
(`vision_config`, [below](#images)) adds a vision tower and projector, trained from scratch: 87 M more with
`DEFAULT_VISION_CONFIG` (tower 83 M, projector 4 M), **1.06 B** in all.
The model is trained by growing it one block at a time, so smaller depths matter too:

| `num_blocks` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| parameters (text) | 0.24 B | 0.34 B | 0.45 B | 0.55 B | 0.66 B | 0.76 B | 0.87 B | 0.97 B |

![Budgie structure: the layer stack, one decoder layer, and the attention patterns](docs/structure.svg)

> **Discontinued (2026-12-06).** Training stopped at stage 4, step 27,779 (eval NLL 2.194 at step 27,750; LAMBADA
> 33.8% / perplexity 32.2 at step 27,000), and the checkpoints were deleted: no Budgie 1 weights will be published. The
> work continues in **Budgie 2** (a KDA-hybrid with a much smaller KV cache), a separate repository. This code stays
> here as a reference; it is no longer developed.
>
> Earlier status: the code, tokenizer and tests are working. The layout changed on 2026-11-04 (one global layer per block, a
> Gated DeltaNet branch) and again on 2026-11-06 (narrower, 10 layers per block, image input), before the restarted
> training produced a checkpoint. On 2026-12-05 the branch rule `lin_rule="kda"` (per-channel decay, [below](#architecture-in-short))
> was added, and the stage-4 training run switched from Gated DeltaNet to it at step 14,500 by a function-preserving
> conversion; eval NLL stayed continuous (2.2040 at step 14,500, 2.2004 at 16,000). The default `BudgieConfig()` and
> `config.json` still use Gated DeltaNet. The Budgie1.0 models are not published yet. Until they are, the examples below
> build a randomly initialised model.

## Install

```bash
git clone <this repository> budgie
cd budgie
pip install -e .            # exposes the repo root as the package `budgie`
pip install -e ".[fast]"    # optional: the causal-conv1d CUDA kernel
pip install -e ".[kernels]" # optional: Liger and xformers kernels (off until switched on, see below)
pip install -e ".[dev]"     # optional: pytest
```

Requires Python 3.10+, `torch>=2.6` and `transformers>=5.15` (developed against transformers 5.15 and
torch 2.13). Without `causal-conv1d` the model uses an equivalent PyTorch convolution, which gives the same
results; the kernel is a little faster on GPU.

### Optional fused kernels

`budgie/kernels.py` can switch on these kernels. They are off by default and every call site keeps its PyTorch path:

| Group (`configure` key) | Kernel | Used for | Package |
|---|---|---|---|
| `liger` | `rms_norm`, `rope`, `loss`, `embedding` | RMSNorm / QK-norm, rotary (also the vision tower's 2-D rotary), fused linear cross entropy on every adaptive-softmax cluster (the vocabulary logits are never built), embedding lookups | `liger-kernel` |
| `xformers` | `attention` | the sink-merged window attention; the vision tower's window and dense global attention (`block_attention`: every window laid end to end, one call with a block-diagonal mask) | `xformers` |
| `flash_attn` | `flash` | FlashAttention 2 for the same window attention (fp16 / bf16, Sm80+, not the V100); takes precedence over `attention`. Without xformers it also runs the tower's `block_attention` (variable-length kernel) | `flash-attn` |
| `fla` | `gated_delta` | flash-linear-attention's `chunk_gated_delta_rule` for the Gated DeltaNet branch (each document a variable-length sequence); training and eval forwards only. Not used for KDA | `flash-linear-attention` |
| `flex` | `sparse_flex`, `vision_flex` | FlexAttention for the compressed + selected global layers (text) and the tower's compressed + selected attention: one block-sparse kernel instead of materialised scores | torch |

```python
from budgie import kernels
kernels.configure(liger=True, xformers=True)     # a group, or one kernel by name (rms_norm, flash, sparse_flex, ...); or BUDGIE_KERNELS=liger,xformers
print(kernels.self_check(torch.device("cuda")))  # runs each enabled kernel on small tensors against PyTorch; a failing one switches itself off
```

`pip install -e ".[kernels]"` installs Liger and xformers only; `flash-attn` and `flash-linear-attention` are installed
separately. Some fused paths are on by default whenever they can run, each with an environment switch to the plain path:
the attention sink's rescaling as one Triton kernel each way (`sink_fused.py`, `BUDGIE_SINK_FUSED=0`), document-masked
convolutions through causal-conv1d's `seq_idx` (`BUDGIE_DOC_CONV_KERNEL=0`), and two patches to Liger's fused linear
cross entropy that remove GPU-host syncs and redundant copies with bitwise-equal results (`BUDGIE_FLCE_NOSYNC=0`,
`BUDGIE_FLCE_LEAN=0`). The linear branch has its own backward paths and switches (`BUDGIE_BRANCH_*`), described in
[docs/architecture.md](docs/architecture.md#computing-the-branch); all are off by default.

Liger kernels the architecture has no use for (SwiGLU / GeGLU, LayerNorm, modulated RMSNorm, multi-token attention, softmax,
sparsemax, mHC, the int2 x int8 matmul) are not used. `tests/test_kernels.py` (needs a CUDA GPU) compares the Liger and
xformers kernels with the PyTorch path on the model's own code, forward and backward; the fla and FlexAttention paths
are tested in `tests/test_gated_delta.py`, `tests/test_sparse.py` and `tests/test_vision_flex.py` (on the CPU through a
reference or a dense stand-in, and against the real kernel where a GPU is present).

## Use

The repository root is the model directory, laid out like a Hugging Face model repo:

```
config.json               default architecture, with auto_map for trust_remote_code
generation_config.json    stops on <eos> and on <|end|> (end of a chat turn)
configuration_budgie.py   BudgieConfig
modeling_budgie.py        BudgieModel, BudgieForCausalLM
*.py                      one module per concern (attention, ffn, embeddings, head, cache, ...)
tokenizer/                tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja
```

The modules are flat on purpose: `trust_remote_code` copies only same-directory imports next to a
checkpoint, so a saved checkpoint is self-contained.

### Build a model

```python
import budgie                                    # registers the Auto classes
from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained(".")         # or budgie.BudgieConfig(num_blocks=4, ...)
model = AutoModelForCausalLM.from_config(config)
print(config.num_hidden_layers, sum(p.numel() for p in model.parameters()) / 1e9)
```

### Load a checkpoint

Models in the [Budgie1.0 collection](https://huggingface.co/Hugodonotexit) are checkpoint
directories: weights, `config.json`, the tokenizer and a copy of the code files, as written by `save_pretrained`.
They load anywhere, without this repository installed:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Hugodonotexit/<model name>", trust_remote_code=True)
tok = AutoTokenizer.from_pretrained("Hugodonotexit/<model name>")
```

`<model name>` is a model in the collection; a local checkpoint directory works the same way.

Inside this repository, the tokenizer is in a subfolder: `AutoTokenizer.from_pretrained(".", subfolder="tokenizer")`.

### Things that differ from a usual causal LM

* **`logits` are log-probabilities.** The adaptive softmax normalises over the whole vocabulary, so without
  `labels` the model returns `log_softmax` output (in token-id order), not raw logits. Pass `labels` to get
  the loss; the logits are then not materialised (`logits=None`). `loss_reduction="sequence"` returns each row's
  summed NLL (`[batch]`, with gradients) instead of the mean, for preference training.
* **The cache is a `BudgieCache`.** Each layer keeps only the keys a later query can still see (window ×
  dilation tokens, everything for global layers, nothing for layers that read another layer's K/V), plus the
  convolution states. `generate()` creates one for you.
* **Single-token decoding runs as a CUDA graph.** On a GPU, `decode.py` replays one captured graph per generated
  token (fixed-size ring buffers for K/V, conv and linear-branch states updated in place) instead of launching
  ~6000 small kernels, which makes decoding about 10x faster at 1k-4k tokens of context and about 7x at 16k.
  It is used for unpadded, `no_grad`, single-token steps; padded batches, beam search, `inputs_embeds` and CPU
  take the eager path, and the cache hands its state back whenever anything else needs it. Set
  `BUDGIE_FAST_DECODE=0` to turn it off.
* **`tok(text)` gives `<bos> text`.** There is no trailing `<eos>`, so a prompt can be continued as it is (the way
  Llama-style tokenizers behave); `tok(text, add_special_tokens=False)` gives the bare ids. A training document is
  `<bos> text <eos>`: append `tok.eos_token_id` yourself when you build one. For lm-evaluation-harness use
  `add_bos_token=True` (`--model_args pretrained=<model>,trust_remote_code=True,add_bos_token=True`): the model needs
  the `<bos>` that documents start with, and with it the context and continuation carry no `<eos>`. A `tokenizer.json`
  from before this change still ends every text with `<eos>`; delete the `<eos>` entries of its `post_processor`
  (`single` and `pair`) to match.
* **Documents are separated by `<bos>`.** The linear branch resets its state at every `<bos>`.
* **Packed documents can be kept apart.** For training on rows that pack several samples (image + caption pairs,
  chats), pass `document_starts` (`[B, T]` bool, True at each sample's first token) to `forward`. Every sample is then
  computed exactly as if it were alone: attention, the short convolutions and the n-gram input stop at its start, the
  linear branch restarts there, and RoPE positions count from 0. Forwards without a cache or padding only;
  see `documents.py` and [docs/architecture.md](docs/architecture.md#document-masking).

### Chat, thinking and tools

```python
msgs = [{"role": "user", "content": "What is 17 * 23?"}]

tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
# <bos><|user|>\nWhat is 17 * 23?<|end|>\n<|assistant|>\n<think>\n
```

**Thinking is always on; there is no toggle.** The generation prompt opens a `<think>` block, the model writes its
reasoning, closes it with `</think>` and answers. When nothing needs working out it closes the block straight away
(`<think>\n\n</think>\n\n`), which is also how answers without reasoning are written in the training data. An
`enable_thinking` argument is ignored. The template also handles `reasoning_content`, `tools=[...]` and
`tool_calls`; see [docs/tokenizer.md](docs/tokenizer.md) for the exact format. Note that no checkpoint has been
trained on the thinking and tool tokens yet.

### Images

Image input is off by default (`vision_config=None`: no extra modules or keys). `model.add_vision()` gives a text
checkpoint Budgie's own vision transformer and a projector, both new and **trained from scratch** (no pretrained
encoder), leaving every text weight as it is. The tower is built from Budgie's parts (RMSNorm, QK-norm, the deep FFN)
with 2-D rotary positions, so any resolution and aspect ratio works. Most tower layers attend within 16 × 16-patch
windows; every 4th is global, with compressed + selected attention (the 2-D form of the text model's sparse global
layers) for large images, so a full screenshot costs ~30× less tower attention than full attention would. A conv stem
replaces the patch embedding, and Q, K/V and the FFN of every tower layer read a 3 × 3 depthwise conv (the text
model's convs, made 2-D), which helps a tower trained from scratch learn locality. As in Qwen3-VL / Qwen3.5, one token covers
32 × 32 px and each image keeps its aspect ratio, between `min_image_tokens` and `max_image_tokens` tokens (64 and
8,192 since 2026-11-13, 4,096 before; per call with `proc(..., max_image_tokens=...)`). A 1920 × 1080 screenshot stays
at full resolution (34 rows × 60 = 2,040 tokens), and so does a 3840 × 2160 one (68 × 120 = 8,160). For images larger
than the tower was trained on, the tower's `rope_extension` (YaRN or linear, as the text model's) stretches the 2-D
rotary positions of its global layers. In the text an image is `<|image_start|>`, then each row of `<|image|>` tokens followed
by `<|image_row|>`, then `<|image_end|>`; the row tokens tell the model the grid's width. The `<|image|>` embeddings
are replaced with the projected image features, and nothing in the span is ever predicted.

```python
from budgie import BudgieProcessor

model.add_vision()                                   # once, on a text model; saved with the checkpoint after that
proc = BudgieProcessor(tok, model.config)
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Where is the Save button?"}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True)          # one <|image|> per image
inputs = proc(text, images=[PIL.Image.open("screen.png")], add_special_tokens=False)
model.generate(**inputs, max_new_tokens=200)         # pixel_values, pixel_attention_mask, spatial_shapes
```

![Budgie image input: the vision tower, what its attention reads, and how it is trained](docs/vision.svg)

**Masked patches.** `BudgieViT(pixel_values, pixel_attention_mask, spatial_shapes, keep=...)` runs only the patches
`keep` marks (a bool per patch of every image), for masked image modelling: attention is among the kept patches only,
the 2-D convs see the dropped ones as zeros (scattered into the full grid, convolved, gathered back) and their pixels
are zeroed before the stem, so nothing of a dropped patch reaches a kept one. It needs images of at most
`dense_max_patches` patches (compressed + selected attention needs the full grid). Consecutive images with the same
number of patches go through the global layers as one batched attention call.

No checkpoint has been trained with images yet. The Budgie 1 tower is pretrained alone first, as a masked
autoencoder at 128, 256 and then 512 px (it sees 25% of the patches; a small decoder that is thrown away rebuilds the
rest), then joins the text model: the projector alone first, then everything, on captions, page reading, screenshots,
GUI grounding and image chat. Because the tower starts from random weights, it needs far more image data than a
pretrained encoder would before it is useful.

## Architecture in short

* **Layers.** A block is `S D2-4 D4-16 D16-64 D4-16 D2-4 S SUM D32-128 D64-256 G_shared`, repeated `num_blocks` times
  (8 by default → 80 layers; `SUM` is not a layer). `S` is local attention (a 2k window); the `D` layers are dilated, named by
  window and reach (`D16-64`: a 16k window at stride 4 reaching 64k back), up to `D64-256`, which reaches 256k; `G_shared` is
  global attention without positional encoding, one per block. Past 256k only the global layers and the linear branch
  see anything, which keeps long contexts cheap: at 1M tokens a global layer averages 512k keys per query and a
  windowed one at most 64k. Every layer is `x += attn(norm(x))` then `x += ffn(norm(x))`.
* **Attention.** Grouped-query, with a depthwise causal convolution on Q and another on K/V, QK-norm, rotary
  positions (not in the global layers), and a learned sink logit per head. The rotary angles are computed in fp64 and
  reduced mod 2π, so they stay exact at 1M positions. Optional for long contexts: `rope_extension` (YaRN or linear
  position stretching) and `global_logit_scale` (a log-length query scale on the global layers past the trained length). Every second block (2nd, 4th, …) reuses the
  K/V of the block before it in its `D32-128`, `D64-256` and `G_shared` layers (`kv_share`), which cuts the KV cache;
  `S`, `D2-4`, `D4-16` and `D16-64` keep their own.
* **Sparse global layers (`sparse_global`).** In every second block the global layer is compressed + selected instead
  of dense, after DeepSeek's NSA: each query sees every earlier 64-token block pooled into one key and value, the 16
  blocks that the previous 16 queries rated highest token by token, and the last 128 tokens, in one softmax. At 1M
  tokens that is ~10k keys per query instead of ~512k, and total attention cost drops to about 0.6× (0.7× at 256k);
  these layers read the dense layer's K/V before them, so the KV cache does not change. The other four global layers
  stay dense for exact lookups. Models with these layers decode on the eager path (no CUDA-graph decoding). With the
  `sparse_flex` kernel, training and eval forwards run them through FlexAttention.
* **FFN.** A causal convolution, then four matrices `d → 1280 → 1280 → 1280 → d`; SiLU after the first and last hidden
  layer and a centred dSiLU after the middle one.
* **Embeddings.** A frequency-sorted adaptive embedding (the 16,384 most frequent tokens at width d, about 94% of
  text; ranks 16,384–32,767 at d/2, 32,768–39,999 at d/4, the last 2,000 at d/8) plus hashed 2- and 3-gram tables with two independent hash heads each, projected up to the
  hidden size. The output head is an adaptive
  softmax tied to the same tables, with logits soft-capped at 50.
* **Linear branch (on when `block_pattern` has a `SUM`).** A Gated DeltaNet branch per block (32 heads × 128) that reads
  the block's input and writes a gated term into the residual stream at the `SUM`, just before the layer that follows
  it. Its fixed-size state maps keys to values: writing a value at a key first erases what was stored there (the delta
  rule), and a learned per-token decay and write strength decide what to keep. Decays start at half-lives spread over
  1k–1M tokens. `lin_rule="kda"` (Kimi Delta Attention) gives every key channel its own decay instead of one per
  head: the head's decay plus a low-rank per-channel term (`lin_gate_rank` 64, +0.33 M parameters per block), capped
  at 1.25 per token and channel. Its per-channel term starts at zero, where KDA is exactly Gated DeltaNet, so a Gated DeltaNet
  checkpoint converts to KDA without changing its outputs. `lin_rule="retention"` gives the earlier fixed-decay branch,
  and a `config.json` without `lin_rule` loads as that. A pattern without `SUM` has no branch (no modules, and no
  `lin_*` keys in `config.json`).

[docs/architecture.md](docs/architecture.md) describes each part and every configuration field.

## Tests

```bash
pytest tests                # CPU only, about 2 minutes (1:45 measured on an 88-thread CPU, 2026-12-05)
```

They cover shapes and log-probabilities, causality, cached decoding against a full forward pass, `generate`,
configuration validation, `save_pretrained` → `from_pretrained` including loading in a fresh process with
`trust_remote_code`, the tokenizer, special tokens and chat template, and the Gated DeltaNet recurrence against its
token-by-token fp64 reference (`tests/test_gated_delta.py`, which also checks the glue around fla's kernel with a
stand-in for it), and the compressed + selected global layers against theirs
(`tests/test_sparse.py`, including a numerical gradient check, the chunked long-sequence path and the FlexAttention
path and its block mask), and image input
(`tests/test_vision.py`, with a tiny random tower; `tests/test_vision_masked.py` for the masked-patch path: keeping
every patch changes nothing, kept outputs never depend on dropped pixels, windows hold only their kept patches;
`tests/test_vision_kernels.py` for the packed window attention and its window order; `tests/test_vision_flex.py` for
the tower's FlexAttention path; `tests/test_vision_yarn.py` for the tower's `rope_extension`), and document masking (`tests/test_documents.py`: packed documents give the
outputs and gradients of each document alone, also in long-context mode). `tests/test_decode.py` checks the
CUDA-graph decode path against the eager one and is skipped when there is no GPU. Tests that need a GPU or an optional
package are skipped without them.

The KDA branch has `tests/test_kda.py`: the chunked recurrence against its token-by-token fp64 reference (outputs,
state and gradients, with documents starting inside chunks and a carried state), equal channels giving exactly Gated
DeltaNet, the `KDA_LAM_MAX` cap, a Gated DeltaNet model converted to KDA with `a_up = 0` giving the same logits, the
decays the model computes from a random `a_up`, cached decoding and the `lin_gate_rank` config round trip.
`tests/test_branch_manual.py` checks the hand-written backward paths (`gated_delta_manual.py`, `kda_manual.py`) against
autograd and the fp64 references, including `torch.autograd.gradcheck` of both `autograd.Function`s, on the CPU.
`tests/test_state_scan.py` checks the Triton state scan (`state_scan.py`) against a plain loop and needs a CUDA GPU.
The fused CUDA kernels ([`fused/`](fused/README.md)) need a GPU and have their own scripts, outside pytest: `fused/kda/test_fused.py` and
`fused/gdn/test_bwd.py` / `test_fwd.py` compare them with fp64 references.

## Repository layout

| Path | Contents |
|---|---|
| `configuration_budgie.py` | `BudgieConfig`, its validation and the derived layer tables |
| `modeling_budgie.py` | `BudgieModel`, `BudgieForCausalLM`, Auto registration |
| `attention.py`, `patterns.py`, `sdpa.py` | attention layer, local / dilated / global patterns, SDPA with sinks |
| `feedforward.py`, `activations.py`, `convolution.py` | FFN, centred dSiLU, causal convolution |
| `embeddings.py`, `head.py` | adaptive + n-gram input, adaptive-softmax head |
| `retention.py` | the linear branch: Gated DeltaNet, KDA and fixed-decay retention (references, chunked forms, the fla glue) |
| `gated_delta_manual.py`, `kda_manual.py` | the branch's chunks as one `autograd.Function` with a hand-written backward (`BUDGIE_BRANCH_MANUAL=1`) |
| `state_scan.py` | Triton kernel for the chunk-to-chunk state recurrence (`BUDGIE_BRANCH_SCAN=triton`) |
| `fused/gdn`, `fused/kda` | the branch's fused CUDA chunk kernels for Gated DeltaNet and KDA (`BUDGIE_BRANCH_FUSED=1`), built on first use, with their fp64 tests ([fused/README.md](fused/README.md)) |
| `kernels.py`, `sink_fused.py` | optional fused kernels (Liger, xformers, FlashAttention, fla, FlexAttention) and their self-checks; the attention sink's rescaling in Triton |
| `chunked.py`, `offload.py` | long-context training: layer halves computed in token chunks, checkpoints in pinned host memory |
| `vision.py`, `processing_budgie.py` | image input: the vision transformer (BudgieViT), pixel shuffle, projector; `BudgieProcessor` |
| `sparse.py` | compressed + selected global attention (`sparse_global`) |
| `documents.py` | document masking: packed documents computed as if alone (`document_starts`) |
| `cache.py` | `BudgieCache` |
| `decode.py` | the CUDA-graph decode path (ring-buffer state, captured single-token step) |
| `norms.py`, `rotary.py`, `decoder.py` | RMSNorm / QKNorm, rotary embeddings, decoder layer |
| `tokenizer/` | tokenizer and chat template |
| `config.json`, `generation_config.json` | default architecture and generation settings |
| `tests/` | pytest suite |
| `docs/` | architecture and tokenizer notes, the structure diagram (`structure.svg`, drawn from `config.json` by `make_structure_diagram.py --lin-rule kda`, so its branch is KDA) and the image-input diagram (`vision.svg`, drawn from `DEFAULT_VISION_CONFIG` by `make_vision_diagram.py`) |

## Licence

The code, configuration and tokenizer in this repository are released under the
[Apache License 2.0](LICENSE) (see also [NOTICE](NOTICE)). The weights of the models in the Budgie1.0-1B
collection are published separately on Hugging Face, and each model's page states its own licence.
