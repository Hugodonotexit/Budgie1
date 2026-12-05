"""Configuration for Budgie, a decoder-only transformer with windowed, dilated and global attention."""

from transformers import PretrainedConfig

# One entry per layer kind. window: tokens each query sees (itself included); None = the whole
# prefix. dilation: the window is taken at stride `dilation` (token i sees i, i-d, i-2d, ...), so
# its reach is window * dilation. conv: kernel of the depthwise causal convs in front of Q and K/V.
# rope: rotary positions (False = none). kv_heads: key/value heads shared by the query heads.
# 2026-11-04: 8 layers per block at hidden 1536 / 12 heads, one global layer per block (was 12 layers at 1024 / 16 heads
# with N, D1-2, D128-256 and a second global kind G; configs saved before carry their own attention_types).
# 2026-11-06: hidden 1472 / FFN 2432 (was 1536 / 2560) so the text model plus the default vision tower and projector
# (DEFAULT_VISION_CONFIG) stays under 2B parameters. The 12 query heads of 128 are unchanged (q_proj is 1472 -> 1536).
DEFAULT_ATTENTION_TYPES = {
    "S": {"window": 2048, "dilation": 1, "conv": 2, "rope": True, "kv_heads": 4},   # local, reach 2k
    "D2-4": {"window": 2048, "dilation": 2, "conv": 2, "rope": True, "kv_heads": 4},   # dilated local, reach 4k
    "D4-16": {"window": 4096, "dilation": 4, "conv": 4, "rope": True, "kv_heads": 4},   # dilated mid, reach 16k
    "D16-64": {"window": 16384, "dilation": 4, "conv": 4, "rope": True, "kv_heads": 2},   # dilated mid, reach 64k
    "D32-128": {"window": 32768, "dilation": 4, "conv": 4, "rope": True, "kv_heads": 2},   # dilated long, reach 128k
    "D64-256": {"window": 65536, "dilation": 4, "conv": 4, "rope": True, "kv_heads": 1},   # dilated long, reach 256k
    "G_shared": {"window": None, "dilation": 1, "conv": 4, "rope": False, "kv_heads": 4},  # global, no positions
}

# "SUM" is not a layer: it marks where the retention branch's output is added back to the residual stream. The branch
# reads the stream at the start of the block and, with a SUM in the pattern, exists in every block. No SUM = no branch.
BRANCH_SUM = "SUM"
DEFAULT_PATTERN = ("S", "D2-4", "D4-16", "D16-64", "D4-16", "D2-4", "S", BRANCH_SUM, "D32-128", "D64-256", "G_shared")
# One multiplier per n-gram hash head. The heads must differ in their multiplier, not just a seed:
# a seed only shifts every hash by a constant, so n-grams that collide under one head would collide
# under all of them.
NGRAM_HASH_BASES = (1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121)
SHARED_KINDS = ("D32-128", "D64-256", "G_shared")
LIN_RULES = ("retention", "gated_delta", "kda")
# Compressed + selected global attention (see sparse.py) in every `every`-th block's global layers (2: the 2nd, 4th, ...).
DEFAULT_SPARSE_GLOBAL = {"every": 2, "compress": 64, "select": 16, "group": 16, "local": 128}
# Image input (vision.py), off unless `vision_config` is set: Budgie's own vision transformer (`tower`, trained from
# scratch with the language model; Budgie layers: RMSNorm, QK-norm, the deep FFN, plus 2-D rotary positions so any
# resolution and aspect ratio works; windowed attention in most layers, compressed + selected global attention in every
# global_every-th layer; 2-D depthwise convs on Q, K/V and the FFN, and a conv stem), a pixel shuffle that merges each `pixel_shuffle` x `pixel_shuffle` patch square
# into one token, and an MLP projector into the residual stream. One token = 32 x 32 px (patch 16 x shuffle 2), as in
# Qwen3-VL / Qwen3.5. The processor resizes each image, keeping its aspect ratio, to between `min_image_tokens` and
# `max_image_tokens` tokens (a 1920 x 1080 screenshot fits at full resolution, 60 x 34 = 2040, and a 3840 x 2160
# one too, 120 x 68 = 8160). The ids are the
# tokenizer's <|image|> / <|image_start|> / <|image_end|> / <|image_row|> (were <reserved_15..18>, which no training
# shard contains); <|image_row|> ends every row of image tokens, so the model sees the grid's width.
DEFAULT_VISION_CONFIG = {
    "tower": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 8, "head_dim": 128,
              "intermediate_size": [1024, 1024, 1024], "patch_size": 16, "num_channels": 3, "rope_theta": 10000.0,
              "rms_norm_eps": 1e-5,
              # attention: windowed (window x window patches) in most layers; every global_every-th layer global,
              # full up to dense_max_patches patches, compressed (compress x compress blocks) + selected (top
              # `select` blocks) + local window above that (vision.py)
              "window": 16, "global_every": 4, "compress": 4, "select": 16, "dense_max_patches": 1536,
              # convs: `conv` x `conv` depthwise 2-D convs on Q, K/V and the FFN input of every layer (0 = none), and a
              # conv stem (stage widths before hidden_size, one per halving of patch_size; None = a Linear patch embedding)
              "conv": 3, "stem": [64, 128, 256],
              # positions for images bigger than trained (vision.rotary_angles; the global layers only): None, or
              # {"type": "yarn", "factor": s, "original_max_position_embeddings": patches along one axis,
              #  "beta_fast", "beta_slow", optional "attention_factor"} as the text model's rope_extension
              "rope_extension": None},
    "pixel_shuffle": 2,
    "min_image_tokens": 64,
    "max_image_tokens": 8192,                  # was 4,096 until 2026-11-13 (VISION_8192_PLAN.md)
    "image_token_id": 18,
    "image_start_id": 19,
    "image_end_id": 20,
    "image_row_id": 21,
}
IMAGE_ID_KEYS = ("image_token_id", "image_start_id", "image_end_id", "image_row_id")
VISION_KEYS = tuple(DEFAULT_VISION_CONFIG)
LINEAR_BRANCH_KEYS = ("lin_rule", "lin_heads", "lin_head_dim", "lin_conv_kernel", "lin_chunk", "lin_half_life_range", "lin_gate_init", "lin_head_gate",
                      "lin_base_heads", "lin_head_stages", "lin_gate_rank")


def check_vision_config(v, vocab_size, reserved_ids):
    """A vision_config dict, validated: the keys of DEFAULT_VISION_CONFIG (and of its tower), a token budget 1 <= min <= max, and four
    distinct image ids inside the vocabulary that are not pad / bos / eos."""
    v = dict(v)
    if set(v) != set(VISION_KEYS):
        raise ValueError(f"vision_config needs exactly the keys {sorted(VISION_KEYS)}, got {sorted(v)}")
    t = v["tower"] = dict(v["tower"])
    t.setdefault("rope_extension", None)                # configs from before 2026-11-13 have no rope_extension
    if set(t) != set(DEFAULT_VISION_CONFIG["tower"]):
        raise ValueError(f"vision_config tower needs exactly the keys {sorted(DEFAULT_VISION_CONFIG['tower'])}, got {sorted(t)}")
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim", "patch_size", "num_channels",
                "window", "global_every", "compress", "select", "dense_max_patches", "conv"):
        t[key] = int(t[key])
        if t[key] < (0 if key in ("dense_max_patches", "conv") else 1):
            raise ValueError(f"vision_config tower needs {key} >= 1, got {t[key]}")
    t["intermediate_size"] = [int(w) for w in (t["intermediate_size"] if isinstance(t["intermediate_size"], (list, tuple))
                                               else [t["intermediate_size"]])]
    if not t["intermediate_size"] or min(t["intermediate_size"]) < 2:
        raise ValueError(f"vision_config tower intermediate_size must be non-empty with every width >= 2, got {t['intermediate_size']}")
    if t["conv"] and t["conv"] % 2 == 0:
        raise ValueError(f"vision_config tower conv must be 0 (off) or an odd kernel size, got {t['conv']}")
    if t["stem"] is not None:
        t["stem"] = [int(c) for c in t["stem"]]
        patch, stages = t["patch_size"], t["patch_size"].bit_length() - 1
        if patch < 2 or patch & (patch - 1) or len(t["stem"]) != stages - 1 or min(t["stem"], default=1) < 1:
            raise ValueError(f"vision_config tower stem needs a power-of-2 patch_size and one width per halving but the "
                             f"last ({stages - 1} for patch_size {patch}), got {t['stem']}")
    if t["window"] % t["compress"]:
        raise ValueError(f"vision_config tower window {t['window']} must be a multiple of compress {t['compress']}")
    if t["head_dim"] % 4:
        raise ValueError(f"vision_config tower head_dim must be a multiple of 4 (2-D rotary: two halves, each split in two), got {t['head_dim']}")
    t["rope_theta"], t["rms_norm_eps"] = float(t["rope_theta"]), float(t["rms_norm_eps"])
    if t["rope_extension"] is not None:
        ext = t["rope_extension"] = dict(t["rope_extension"])
        if ext.get("type") not in ("linear", "yarn") or float(ext.get("factor", 0)) < 1:
            raise ValueError(f"vision_config tower rope_extension needs type 'linear' or 'yarn' and factor >= 1, got {ext}")
        if ext["type"] == "yarn" and not ext.get("original_max_position_embeddings"):
            raise ValueError("vision_config tower rope_extension type 'yarn' needs original_max_position_embeddings "
                             "(patches along one axis)")
        if "attention_factor" in ext and not float(ext["attention_factor"]) > 0:
            raise ValueError(f"vision_config tower rope_extension attention_factor must be > 0, got {ext['attention_factor']}")
    for key in ("pixel_shuffle", "min_image_tokens", "max_image_tokens"):
        v[key] = int(v[key])
    if v["pixel_shuffle"] < 1 or not 1 <= v["min_image_tokens"] <= v["max_image_tokens"]:
        raise ValueError(f"vision_config needs pixel_shuffle >= 1 and 1 <= min_image_tokens <= max_image_tokens, got {v}")
    ids = [int(v[k]) for k in IMAGE_ID_KEYS]
    if len(set(ids)) != len(ids) or not all(0 <= i < vocab_size for i in ids) or set(ids) & set(reserved_ids):
        raise ValueError(f"vision_config image ids must be {len(ids)} distinct ids in the vocabulary, none of pad/bos/eos "
                         f"{reserved_ids}, got {ids}")
    v.update(zip(IMAGE_ID_KEYS, ids))
    return v


class BudgieConfig(PretrainedConfig):
    """Decoder-only transformer built from repeated blocks of attention layers.

    Depth: `block_pattern` (one entry per layer, keys of `attention_types`, plus at most one "SUM") repeated
    `num_blocks` times. "SUM" is not a layer, only the place where the retention branch is added back (below).
    num_hidden_layers (the entries other than SUM, times num_blocks) is derived and cannot be set.

    Every layer is  x += attn(norm(x))  then  x += ffn(norm(x)).
    Attention: Q reads a depthwise causal conv of norm(x), K/V read a second one; QK-norm; a learned
    sink logit per head (an extra softmax slot that attends to nothing); windowed / dilated / global
    per the layer's kind; grouped-query.

    FFN: a depthwise causal conv, then a stack of linear layers, deeper than the usual two. It is
    d -> w1 -> w2 -> ... -> wn -> d, with `intermediate_size` = [w1 .. wn] the hidden widths, so it
    has n + 1 matrices. After hidden layer k the activation is SiLU, except the middle one
    (k = n // 2), which is a dSiLU shifted so it is 0 at 0. [2048, 2048, 2048] at d = 1024 is
    W1 1024->2048, W2 2048->2048, W3 2048->2048, W4 2048->1024. An int w means
    [w] * ffn_hidden_layers. A list of such lists (one per block, or one per layer) gives
    different layers different shapes.

    `kv_share` maps a reader layer to the earlier owner layer of the same kind whose K/V it reuses
    (the reader keeps its own Q side and FFN, and has no K/V projection, K/V conv or K/V cache).
    The default shares between consecutive blocks: blocks 2, 4, ... read from blocks 1, 3, ... for the
    layers whose kind is in SHARED_KINDS (by default the long dilated kinds and G_shared). Pass {} to turn sharing off.

    Input: tokens embedded with a frequency-sorted adaptive embedding (clusters split at
    `adaptive_cutoffs` in frequency rank, each `adaptive_div` times narrower than the last, projected
    back up to hidden_size) plus hashed n-gram embeddings of the previous n tokens for each order
    in `ngram_orders`. Each order has a table of `ngram_buckets` rows of `ngram_dim` dims (default
    hidden_size // 8: many narrow rows collide far less than few wide ones for the same parameters).
    Every n-gram is hashed by `ngram_heads` independent hash functions, each into its own slice
    (ngram_buckets / ngram_heads rows) of that table; the heads' rows are concatenated and projected
    up to hidden_size by a learned Linear, so two n-grams that collide under one hash are still
    told apart by the others.
    Output: an adaptive softmax tied to the adaptive tables, with logits soft-capped
    at `logit_softcap`. `adaptive_cutoffs=[]` makes it an ordinary full softmax.
    The frequency order is a buffer of the model (`embed.rank_of`), identity until set.

    `global_logit_scale` (None = off) multiplies the queries of the global (window None) layers by
    max(1, ln(p + 1) / ln(L)) at absolute position p, {"type": "log", "trained_length": L}: a softmax over more
    keys than training saw is sharpened back in proportion to log(keys) (Scalable-Softmax). It is exactly 1
    for every position below L, so it changes nothing inside the trained length.

    `sparse_global` (None = off) turns the global layers of every `every`-th block (2: the 2nd, 4th, ...; with the
    default kv_share these are the layers that read the block before's K/V) into compressed + selected attention
    (sparse.py): each query sees the K/V pooled `compress` tokens at a time, the `select` blocks of `compress`
    tokens that the previous `group` queries rated highest, and the last `local` tokens exactly, in one softmax.
    At 1M tokens that is ~10k keys per query instead of ~512k. A config.json written before `sparse_global`
    existed loads with it off.

    `vision_config` (None = text only) adds image input (vision.py): keys as in DEFAULT_VISION_CONFIG. An image of
    rows x cols tokens (its own aspect ratio, 32 x 32 px per token, min_image_tokens..max_image_tokens in all) is
    <|image_start|>, then per row cols x <|image|> and one <|image_row|>, then <|image_end|> in input_ids (see
    processing_budgie.py); the <|image|> embeddings are replaced by the projected vision features. None of the four
    image ids is ever predicted (their labels are ignored). A text checkpoint gains it with
    BudgieForCausalLM.add_vision(). A config.json without the key is text only.

    Optional retention branch (see retention.py), on when `block_pattern` has a "SUM". It is a
    small linear-attention branch (`lin_heads` heads of `lin_head_dim`, decay half-lives spread
    log-uniformly over `lin_half_life_range`, `lin_chunk` tokens per chunk) that reads each block's
    input, in parallel with the local layers, and adds its gated output to the residual stream at the
    SUM, i.e. just before the layer that follows it (so SUM cannot be last). It resets at every document
    start (a `bos_token_id` token).
    `lin_rule` is its state update. "retention": fixed decay per head, every token added in with the same
    weight. "gated_delta" (Gated DeltaNet, Yang et al. 2025): before writing a token's value at its key, the
    state's current value at that key is erased (the delta rule), with a per-token write strength beta and a
    per-token decay that starts at the head's half-life and learns to shorten or lengthen it; less forgetful
    at long range because a new fact replaces the old one at its key instead of piling on top of it.
    "kda" (Kimi Delta Attention, Kimi Linear 2025): the same delta rule with the decay per key channel instead of per
    head: lam [B, T, H, dk] = the head's half-life times softplus(a_proj(u) + dt_bias + a_up(a_down(u))), where the
    low-rank (`lin_gate_rank`) a_up starts at zero, so a converted Gated DeltaNet starts as exactly the same function.
    A config.json written before `lin_rule` existed has a retention branch and loads as "retention".
    `lin_head_gate` adds a per-token, per-head sigmoid gate on the branch's head outputs.
    `lin_base_heads` is set when a trained branch was widened (grow_branch.py): its first `lin_base_heads`
    heads keep the half-lives they were trained with, and the other heads take the positions in between
    (see retention.branch_half_lives). None (not written to config.json) = every head is on one grid.
    A branch widened twice records every size in `lin_head_stages` (e.g. [4, 16, 32]); each stage's new heads
    go halfway between the heads that already exist, and `lin_base_heads` is then the first entry.
    Turned off (no SUM), the model has no extra modules or parameters and the `lin_*` fields are not
    written to config.json. A config.json from before SUM existed has `linear_branch`: "before_G" loads
    with a SUM put before the block's first G layer, "none" or no key loads without one.
    """

    model_type = "budgie"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=42000,
        hidden_size=1024,
        block_pattern=DEFAULT_PATTERN,
        num_blocks=8,
        intermediate_size=(1280, 1280, 1280),
        ffn_hidden_layers=3,
        num_attention_heads=8,
        head_dim=128,
        attention_types=None,
        kv_share=None,
        qk_norm=True,
        attention_sinks=True,
        ffn_conv_kernel=4,
        ngram_orders=(2, 3),
        ngram_buckets=262144,
        ngram_dim=196,
        ngram_heads=2,
        adaptive_cutoffs=(16384, 32768, 40000),
        adaptive_div=2,
        logit_softcap=50.0,
        lin_rule="gated_delta",
        lin_heads=32,
        lin_head_dim=128,
        lin_conv_kernel=4,
        lin_chunk=128,
        lin_half_life_range=(1024, 1048576),
        lin_gate_init=0.05,
        lin_head_gate=True,
        lin_base_heads=None,
        lin_head_stages=None,
        lin_gate_rank=64,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        rope_extension=None,
        global_logit_scale=None,
        sparse_global=DEFAULT_SPARSE_GLOBAL,
        vision_config=None,
        max_position_embeddings=1048576,
        initializer_range=0.025,
        fp32_residual=True,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        **kwargs,
    ):
        kwargs.pop("num_hidden_layers", None)  # derived
        self.block_pattern = list(block_pattern)
        self.num_blocks = int(num_blocks)
        self.attention_types = {k: dict(v) for k, v in (attention_types or DEFAULT_ATTENTION_TYPES).items()}
        unknown = sorted(set(self.layer_pattern) - set(self.attention_types))
        if unknown:
            raise ValueError(f"block_pattern uses {unknown}, which are not in attention_types {sorted(self.attention_types)}")
        if self.block_pattern.count(BRANCH_SUM) > 1 or self.block_pattern[-1:] == [BRANCH_SUM]:
            raise ValueError(f"block_pattern may have one {BRANCH_SUM!r}, followed by a layer in the same block, got {self.block_pattern}")
        for kind, spec in self.attention_types.items():
            if spec["window"] is not None and spec["window"] < 2:
                raise ValueError(f"attention type {kind}: window must be >= 2 or None, got {spec['window']}")
            if spec["dilation"] < 1 or spec["conv"] < 2:
                raise ValueError(f"attention type {kind}: need dilation >= 1 and conv >= 2, got {spec}")
            if num_attention_heads % spec["kv_heads"]:
                raise ValueError(f"attention type {kind}: {num_attention_heads} heads not divisible by kv_heads {spec['kv_heads']}")
        self.num_hidden_layers = len(self.layer_pattern) * self.num_blocks

        if isinstance(intermediate_size, (list, tuple)):
            intermediate_size = [list(map(int, w)) if isinstance(w, (list, tuple)) else int(w) for w in intermediate_size]
            per_layer_shapes = intermediate_size and isinstance(intermediate_size[0], list)
            if per_layer_shapes and len(intermediate_size) not in (self.num_blocks, self.num_hidden_layers):
                raise ValueError(
                    f"intermediate_size has {len(intermediate_size)} FFN shapes; expected {self.num_blocks} (per block) "
                    f"or {self.num_hidden_layers} (per layer)")
        widths = [w for shape in (intermediate_size if isinstance(intermediate_size, list) else [intermediate_size])
                  for w in (shape if isinstance(shape, list) else [shape])]
        if not widths or min(widths) < 2 or (isinstance(intermediate_size, list) and not intermediate_size):
            raise ValueError(f"intermediate_size must be non-empty with every width >= 2, got {intermediate_size}")
        self.intermediate_size = intermediate_size
        self.ffn_hidden_layers = int(ffn_hidden_layers)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.attention_sinks = attention_sinks
        self.ffn_conv_kernel = ffn_conv_kernel
        self.ngram_orders = [int(n) for n in ngram_orders]
        self.ngram_buckets = int(ngram_buckets)
        self.ngram_dim = int(ngram_dim) if ngram_dim is not None else hidden_size // 8
        self.ngram_heads = int(ngram_heads)
        if self.ngram_dim < 1:
            raise ValueError(f"ngram_dim must be >= 1, got {self.ngram_dim}")
        if not 1 <= self.ngram_heads <= len(NGRAM_HASH_BASES):
            raise ValueError(f"ngram_heads must be between 1 and {len(NGRAM_HASH_BASES)}, got {self.ngram_heads}")
        if self.ngram_buckets % self.ngram_heads:
            raise ValueError(f"ngram_buckets {self.ngram_buckets} must divide evenly into ngram_heads {self.ngram_heads} slices")
        self.adaptive_cutoffs = [int(c) for c in adaptive_cutoffs]
        self.adaptive_div = adaptive_div
        self.logit_softcap = logit_softcap
        cuts = self.adaptive_cutoffs
        if cuts != sorted(set(cuts)) or (cuts and (cuts[0] < 1 or cuts[-1] >= vocab_size)):
            raise ValueError(f"adaptive_cutoffs must be increasing and inside (0, vocab_size), got {cuts}")
        for i in range(len(cuts) + 1):
            width = hidden_size // adaptive_div**i
            if width < 1:
                raise ValueError(f"adaptive cluster {i} would have width {width}; it must be >= 1")
        self.lin_heads, self.lin_head_dim = int(lin_heads), int(lin_head_dim)
        self.lin_conv_kernel, self.lin_chunk = int(lin_conv_kernel), int(lin_chunk)
        self.lin_half_life_range = [float(lin_half_life_range[0]), float(lin_half_life_range[1])]
        self.lin_gate_init, self.lin_head_gate = float(lin_gate_init), bool(lin_head_gate)
        self.lin_base_heads = None if lin_base_heads is None else int(lin_base_heads)
        stages = None if not lin_head_stages else [int(n) for n in lin_head_stages]
        given_stages = stages                                  # as written, for the check below
        if stages is not None and len(stages) == 2 and self.lin_base_heads in (None, stages[0]):
            self.lin_base_heads, stages = stages[0], None          # one widening: the older, shorter spelling
        self.lin_head_stages = stages
        if lin_rule not in LIN_RULES:
            raise ValueError(f"lin_rule must be one of {LIN_RULES}, got {lin_rule!r}")
        self.lin_rule = lin_rule
        self.lin_gate_rank = int(lin_gate_rank)
        if stages is not None:
            self.lin_base_heads = stages[0]
        if self.has_branch:
            if self.lin_head_dim < 1:
                raise ValueError(f"lin_head_dim must be >= 1, got {self.lin_head_dim}")
            lo, hi = self.lin_half_life_range
            if self.lin_heads < 1 or self.lin_conv_kernel < 2 or self.lin_chunk < 1 or not 0 < lo <= hi:
                raise ValueError("need lin_heads >= 1, lin_conv_kernel >= 2, lin_chunk >= 1 and 0 < lin_half_life_range[0] <= [1]")
            base = self.lin_base_heads
            if base is not None and not (1 <= base <= self.lin_heads and self.lin_heads % base == 0):
                raise ValueError(f"lin_base_heads must divide lin_heads ({self.lin_heads}), got {base}")
            if given_stages is not None and not (given_stages[-1] == self.lin_heads and given_stages[0] >= 1
                                                 and all(a < b and b % a == 0 for a, b in zip(given_stages, given_stages[1:]))):
                raise ValueError(f"lin_head_stages must increase, each a multiple of the one before, and end at lin_heads "
                                 f"({self.lin_heads}), got {given_stages}")
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        if rope_extension is not None:
            rope_extension = dict(rope_extension)
            if rope_extension.get("type") not in ("linear", "yarn") or float(rope_extension.get("factor", 0)) < 1:
                raise ValueError(f"rope_extension needs type 'linear' or 'yarn' and factor >= 1, got {rope_extension}")
            if rope_extension["type"] == "yarn" and not rope_extension.get("original_max_position_embeddings"):
                raise ValueError("rope_extension type 'yarn' needs original_max_position_embeddings")
        self.rope_extension = rope_extension
        if global_logit_scale is not None:
            global_logit_scale = dict(global_logit_scale)
            if global_logit_scale.get("type") != "log" or int(global_logit_scale.get("trained_length", 0)) < 2:
                raise ValueError(f"global_logit_scale needs type 'log' and trained_length >= 2, got {global_logit_scale}")
            global_logit_scale["trained_length"] = int(global_logit_scale["trained_length"])
        self.global_logit_scale = global_logit_scale
        if sparse_global is not None:
            sparse_global = {k: int(v) for k, v in dict(sparse_global).items()}
            if set(sparse_global) != set(DEFAULT_SPARSE_GLOBAL):
                raise ValueError(f"sparse_global needs exactly the keys {sorted(DEFAULT_SPARSE_GLOBAL)}, got {sorted(sparse_global)}")
            sg = sparse_global
            if sg["every"] < 1 or sg["compress"] < 2 or sg["select"] < 1 or sg["group"] < 1 or sg["local"] < sg["group"]:
                raise ValueError(f"sparse_global needs every >= 1, compress >= 2, select >= 1, group >= 1 and local >= group, got {sg}")
        self.sparse_global = sparse_global
        self.vision_config = None if vision_config is None else check_vision_config(vision_config, vocab_size, (pad_token_id, bos_token_id, eos_token_id))
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.fp32_residual = fp32_residual
        self.use_cache = use_cache

        if kv_share is None:
            kv_share = self._default_kv_share()
        self.kv_share = {int(r): int(o) for r, o in kv_share.items()}  # JSON turns the keys into strings
        kinds = self.layer_kinds
        for reader, owner in self.kv_share.items():
            if not (0 <= owner < reader < self.num_hidden_layers) or kinds[owner] != kinds[reader] or owner in self.kv_share:
                raise ValueError(f"kv_share {reader} <- {owner}: the owner must be an earlier layer of the same kind that is not itself a reader")

        # Written out explicitly: save_pretrained only adds the entry for the class being
        # saved, so saving a BudgieForCausalLM would otherwise leave AutoModel unresolvable.
        kwargs.setdefault("auto_map", {
            "AutoConfig": "configuration_budgie.BudgieConfig",
            "AutoModel": "modeling_budgie.BudgieModel",
            "AutoModelForCausalLM": "modeling_budgie.BudgieForCausalLM",
        })
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.num_hidden_layers = len(self.layer_pattern) * self.num_blocks

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = dict(config_dict)
        old = config_dict.pop("linear_branch", "none")   # written before SUM: the branch sat before the block's first G
        pattern = list(config_dict.get("block_pattern", DEFAULT_PATTERN))
        if old == "before_G" and BRANCH_SUM not in pattern and "G" in pattern:
            pattern.insert(pattern.index("G"), BRANCH_SUM)
            config_dict["block_pattern"] = pattern
        if BRANCH_SUM in config_dict.get("block_pattern", ()):
            config_dict.setdefault("lin_rule", "retention")   # written before lin_rule existed: the fixed-decay branch
        if "block_pattern" in config_dict:
            config_dict.setdefault("sparse_global", None)      # a saved config from before sparse_global: every global layer dense
        return super().from_dict(config_dict, **kwargs)

    def to_dict(self):
        """With the retention branch off, the branch fields are left out, so an old config.json and a
        newly saved one are identical."""
        d = super().to_dict()
        for key in ("rope_extension", "global_logit_scale", "sparse_global", "vision_config"):
            if d.get(key) is None:
                d.pop(key, None)                    # unset: config.json stays as before the field existed
        if not self.has_branch:
            for key in LINEAR_BRANCH_KEYS:
                d.pop(key, None)
        else:
            for key in ("lin_base_heads", "lin_head_stages"):
                if d.get(key) is None:
                    d.pop(key, None)        # a branch that was never widened writes the same config.json as before
            if d.get("lin_rule") != "kda":
                d.pop("lin_gate_rank", None)   # only the per-channel gate has it: older config.json files stay the same
        return d

    def lin_stages(self):
        """The branch's head counts over its life, e.g. [4, 16, 32]: the first is the grid it was built on,
        each later one a widening (see retention.branch_half_lives). [lin_heads] if it was never widened."""
        if self.lin_head_stages:
            return list(self.lin_head_stages)
        return [self.lin_base_heads, self.lin_heads] if self.lin_base_heads not in (None, self.lin_heads) else [self.lin_heads]

    @property
    def has_vision(self):
        return getattr(self, "vision_config", None) is not None

    @property
    def image_pixels_per_token(self):
        """Side in pixels of the square one image token covers (patch_size * pixel_shuffle, 32); None without vision."""
        if not self.has_vision:
            return None
        return self.vision_config["tower"]["patch_size"] * self.vision_config["pixel_shuffle"]

    @property
    def layer_pattern(self):
        """block_pattern without the SUM: one entry per layer of a block."""
        return [k for k in self.block_pattern if k != BRANCH_SUM]

    @property
    def has_branch(self):
        return BRANCH_SUM in self.block_pattern

    @property
    def branch_pos(self):
        """Index in a block of the layer the branch's output is added in front of; None without a branch."""
        return self.block_pattern.index(BRANCH_SUM) if self.has_branch else None

    @property
    def layer_kinds(self):
        return self.layer_pattern * self.num_blocks

    def layer_spec(self, i):
        return self.attention_types[self.layer_kinds[i]]

    def sparse_spec(self, i):
        """The sparse_global settings if layer i is a compressed + selected global layer, else None."""
        sg = getattr(self, "sparse_global", None)
        if sg is None or self.layer_spec(i)["window"] is not None:
            return None
        return sg if (i // len(self.layer_pattern) + 1) % sg["every"] == 0 else None

    def kv_owner(self, i):
        """The layer whose K/V layer i reads, or None if layer i computes its own."""
        return self.kv_share.get(i)

    def _default_kv_share(self):
        """Odd-numbered blocks (2nd, 4th, ...) read the D4 / D8 / D16 / G layers of the block before them."""
        size, share = len(self.layer_pattern), {}
        for block in range(1, self.num_blocks, 2):
            for pos, kind in enumerate(self.layer_pattern):
                if kind in SHARED_KINDS:
                    share[block * size + pos] = (block - 1) * size + pos
        return share

    @property
    def ffn_shapes(self):
        """The hidden widths of every layer's FFN: a list (one per layer) of lists."""
        w = self.intermediate_size
        if not isinstance(w, list):
            return [[w] * self.ffn_hidden_layers] * self.num_hidden_layers
        if not isinstance(w[0], list):
            return [list(w)] * self.num_hidden_layers
        if len(w) == self.num_hidden_layers:
            return [list(s) for s in w]
        return [list(s) for s in w for _ in self.layer_pattern]  # one per block

    @property
    def adaptive_cuts(self):
        """Boundaries of the frequency-rank clusters: [0, *cutoffs, vocab_size]."""
        return [0, *self.adaptive_cutoffs, self.vocab_size]
