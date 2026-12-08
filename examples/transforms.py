"""Transforms: random changes to the weights of a Gemma 3 that keep what it computes, and pictures
of the locker of locker.py with them applied.

A layer of Gemma 3 adds its attention and then its MLP block to the stream x. The block is

    x = x + post_norm(w_out @ (gelu(w_gate @ z) * (w_value @ z))),    z = pre_norm(x),

with pre_norm(x) = g * x / rms(x) and post_norm(y) = p * y / rms(y): g and p are weights, one
for each feature. In a checkpoint w_gate is gate_proj, w_value up_proj and w_out down_proj. The
attention reads x through a pre-norm too, and writes through a post-norm. Its queries and keys
go through norms of their own, q_norm and k_norm, before RoPE turns them. The logits are
final_norm(x) @ embedding.T, with the embedding that also makes x: Gemma ties the two.

In a SwiGLU, w_silu is w_gate here, w_gate is w_value and w_last is w_out. Exact means equal up
to rounding, and up to eps equal but for the 1e-6 that a norm adds to the mean square.

These keep what any Gemma 3 computes:

- fold_norms (set_wn_to_ones), scale_norms (scale_norm_params): a pre-norm weight goes into the
  columns of its feature in the projections that read through it, or a factor of it comes out
  of them. Exact, with either sign, as the RMS is that of x.
- permute_units (permute_features), permute_heads: the hidden units of each MLP in a random
  order; the key-value heads of each attention, and the query heads that share each. Exact.
- scale_values (scale_features, w_gate and w_last): the value of a hidden unit is multiplied by
  a random factor, and its output weights divided by it. Exact, with either sign.
- mix_values: the values of a key-value head are mapped by a random invertible matrix B, and
  the output weights of each head that reads them by the inverse of B. Exact.
- scale_queries_keys: q_norm is multiplied on each pair of dimensions that RoPE turns together,
  and k_norm divided there. Exact. And each query head and key head is multiplied by a factor
  above 0, which q_norm and k_norm divide out. Up to eps.
- scale_matrices (norm_stdevs): w_value and w_out of each layer get a deviation of 1. The
  post-norm divides any factor out, up to eps. Next to Gemma 3 270M, some layers output less
  than eps at some tokens: 7e-9 in layer 22. There the post-norm divides by 0.001, not by the
  RMS, and the factor, 7500 there, changes what they add.
- scale_stream: the embedding and every post-norm are multiplied by a factor c, and the final
  norm by 1 / c. Every pre-norm divides c out. Up to eps.
- And the features of the stream in a random order, with random signs: see rotate_stream.

For a Gemma 3 with generic weights, these are all: symmetry.py finds no other. The
small changes of the weights that keep every logit form the null space of the Jacobian of all
logits by all weights. It computes that null space, in float64, for 4 small Gemma 3s with
random weights (2 or 3 layers, 1 or 2 key-value heads), and the span of the small steps of the
transforms above. Their dimensions are equal, 111, 157, 154 and 219, and the null space lies in
that span: each of its principal cosines is 1 to 12 digits. Every other direction changes the
logits, and by far: the singular values of the Jacobian jump from 1e-15 of the largest to 3e-5
or more. A layer has 2 d + hidden + kv_heads * head_dim^2 + head_dim / 2 + heads + kv_heads + 2
of them, and the stream 1. Of those, heads + kv_heads + 2 per layer and the 1 hold only up to
eps: with eps, the null space is the rest, 100 of the 111. Permutations and signs take no
small step, so the Jacobian does not see them.

The locker's weights are not generic: most are 0, and many are equal. That allows more:

- rotate_stream (orthogonal): a rotation Q of the stream. Each layer reads Q x and writes Q y.
  Its readers become w @ Q.T, with the pre-norms folded in, and its writers Q @ w. In a SwiGLU
  stack the layer after w_last reads only what w_last wrote. Here every later layer reads the
  sum of all that the layers before wrote, so the rotation must be the same for the whole
  stream, embedding included. And a post-norm multiplies after it divides by the RMS: p * Q y
  is Q (p * y) only where Q moves a feature to features of the same weight p, or to features
  that the projection never writes, where p multiplies 0s and any p will do. So is the final
  norm, as the embedding is tied: any weight will do on features without a column. Q rotates
  within blocks in which each post-norm and the final norm need one weight at most (see
  `rotation_blocks`), then permutes the features and flips their signs, with the norm weights
  along. Blocks are also of one size: bf16 keeps 8 bits of a sum, so a rotation of a large
  feature into a small one would lose the small one's bits. Next to Gemma 3 270M, 1004 of the
  circuit's 1020 features rotate, in 9 blocks of up to 263. The pretrained features stay out:
  no two of them share a block, as each has norm weights of its own, and the 10 of 640 that
  share one with the circuit's (rotate_stream_with_pretrained) cost the locker 96% or more of
  its answers in bf16, on 4 seeds; next to the 2.7M model, none. rotate_whole_stream draws Q
  from all rotations: the norms then no longer fit.
- mix_shared_gates: the hidden units of an MLP whose gates have the same weights multiply their
  values by the same gelu(gate). So their values may be mapped by a random invertible matrix,
  and their output weights by its inverse. Up to 708 units of a layer share one next to Gemma
  3 270M.
- fill_zero_reads: a feature that is 0 wherever a pre-norm reads it may be read with any
  weights: 931 of the 1660 features before the first layer, next to Gemma 3 270M.
- add_decoys: the hidden units that the circuit leaves empty get random gate and output
  weights, and value weights of 0: they output 0, whatever the size of the others.
- fill_dead_norms: a norm weight that multiplies only 0s may take any value.
- rotate_dropped: the rows that a post-norm multiplies by 0, as the anchor's (see
  lower_stream.py), only add to the RMS that it divides by: a rotation of them keeps their
  squares. One turns the anchor of each layer, 16 equal rows, into one, and 0s.
- scale_gates (scale_features, w_silu and w_last): the gate of a hidden unit is multiplied by a
  factor s of 1 or more, and its output weights divided by s. Exact for ReLU, not for GELU:
  gelu(s * a) / s is within 0.001 of gelu(a) only where |a| is 3.5 or more. The locker's units
  keep their gates that far from 0, and the pretrained model's mostly under 1.5: so
  scale_locker_gates scales only the locker's. It gives the two units of a step (see next_to.py)
  one factor. Their gates have the same weights, which bf16 rounds alike, so the step, their
  difference, keeps its size. With a factor for each unit, the two round differently: in bf16
  the locker then answers right after 1 text in 20.

These are not all for the locker. Its streams are not generic either: some features are equal
at every token, as the copies of a constant 1 are, and only the sum of their weights counts.
And its answers win by margins, which small changes keep. So which changes keep what it computes
depends on the texts it sees: no list of transforms spans them.

`transform` is all the exact ones and scale_locker_gates. transform_filled adds decoys, and
reads FILL times as large as the others; transform_float32 reads as large as the others, and
rotates the pretrained features too. Next to Gemma 3 270M, with the seeds of this file, the
logits change by at most this much, and in bf16 this share of answers stays right: of the
locker's, and of the pretrained model's top tokens, where they lead by a logit (see `compare`):

    transform                    float32 change    in bf16
                                 locker    text    locker   text
    fold_norms, scale_norms,      0.0005  0.00004    100%   100%
      permute_units, scale_values,
      mix_values, scale_stream,
      permute_heads, rotate_stream,
      mix_shared_gates, fill_zero_reads,
      add_decoys, fill_dead_norms,
      rotate_dropped
    scale_queries_keys            0.0007    0.001    100%   100%
    scale_matrices                   2.2        8    100%   100%
    scale_gates                      7.9       15      5%    78%
    scale_locker_gates            0.0004    0.002    100%   100%
    scale_locker_gates_apart      0.0004    0.002      4%   100%
    scale_locker_gates_below_1        41     0.03      4%   100%
    rotate_stream_with_pretrained 0.0003  0.00004      0%   100%
    rotate_whole_stream              110       59      0%     0%
    transform                      0.003    0.003    100%   100%
    transform_filled              0.0006    0.002    100%   100%
    transform_float32             0.0005    0.002      0%    55%

The picture of transform_filled is grey but for what no exact transform changes. A layer's
gates keep their size, which GELU pins, and so does its output, which the norm after it divides
out only up to its epsilon: so the decoys, of one size in every layer, are what make the layers
alike, and next to Gemma 3 270M one layer has no empty units for them. A layer reads lighter
where the circuit reads than where fill_zero_reads fills, as bf16 keeps the fills small. And
the anchor (see lower_stream.py) is 0 in the output weights: its post-norm weight is 0, so that
it only sets the RMS that the post-norm divides by. rotate_dropped turns it into one row of
each layer, and the rest of its rows into 0s, which decoys can fill. uniform.py goes further:
the locker on layers of its own, without the anchor, and decoys in every layer, as many and as
far-reaching, make the whole picture grey.

Run: uv run --with huggingface_hub examples/transforms.py [out] [--tiny]
This applies each transform at random to the model that pictures.py draws as locker.svg, and
prints how much it changes the logits: after the locker's texts, <bos>, a seed token and an
input token, and on a text where the pretrained model answers. It then rounds the weights to
bf16, as a checkpoint does, and prints how many next tokens stay right. It draws the model of
each transform in `out` (by default "out"), but those of UNSEEN, in 4 minutes with 28 GB of
memory. With --tiny, the model is next to beside.TINY_PRETRAINED instead: 30 seconds.
"""

import copy
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import locker
import numpy as np

from reifier import checkpoint, gemma, next_to
from reifier.picture import gemma_blocks, picture
from reifier.tiles import tiles
from reifier.transformer import transformer

# The pre-norms, and the projections that read the stream through each.
READERS = {
    "input_layernorm": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "pre_feedforward_layernorm": ["mlp.gate_proj", "mlp.up_proj"],
}
# The projections that write to the stream, and the post-norm through which each writes.
WRITERS = {
    "self_attn.o_proj": "post_attention_layernorm",
    "mlp.down_proj": "post_feedforward_layernorm",
}
SEEDS = 4  # the seed tokens that the locker is checked on: the password and 3 others
INPUTS = range(1000, 1032)  # the input tokens: the lowest 5 bits of their ids take every value
TEXT = 128  # the tokens of the text on which the pretrained model is compared, after <bos>
LEAD = 1.0  # its top token counts where it leads the next by this many logits, as in matrix.py
THREADS = 3  # transforms at a time: each holds a copy of the model, 5 GB next to Gemma 3 270M
FILL = 0.02  # how large the weights of transform_filled's fill_zero_reads are: see `transform`
# The transforms that leave the picture as it was: it folds the norms in, shades weights by rank
# (see picture.py), and shows no attention.
UNSEEN = {
    "fold_norms",
    "scale_norms",
    "mix_values",
    "scale_queries_keys",
    "scale_stream",
    "permute_heads",
    "fill_dead_norms",
}


def layer_names(config: dict) -> list[str]:
    """What the name of each tensor of a layer starts with: "layers.0." and so on."""
    return [f"layers.{layer}." for layer in range(len(config["layer_types"]))]


def mlps(weights, config: dict) -> list[str]:
    """The layer names of the layers that have an MLP block."""
    return [name for name in layer_names(config) if name + "mlp.gate_proj.weight" in weights]


def random_factors(rng, count: int, sigma: float, signs: bool = True) -> np.ndarray:
    """`count` factors whose logs are normal around 0 with deviation `sigma`, each one negative
    half of the time if `signs` (get_lognormal_scalars), as float32."""
    factors = rng.lognormal(0.0, sigma, count)
    if signs:
        factors *= rng.choice([-1, 1], count)
    return factors.astype(np.float32)


def random_rotation(rng, size: int) -> np.ndarray:
    """A rotation of `size` dimensions, drawn evenly from all of them, as float32."""
    q, r = np.linalg.qr(rng.standard_normal((size, size)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def fold_norms(weights, config: dict, rng=None):
    """Fold each pre-norm into the projections that read through it: its norm multiplies by 1."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        for norm, readers in READERS.items():
            norm = layer + norm + ".weight"
            if norm in weights:
                for reader in readers:
                    if layer + reader + ".weight" in weights:
                        weights[layer + reader + ".weight"] *= offset + weights[norm]
                weights[norm][:] = 1 - offset


def scale_norms(weights, config: dict, rng, sigma: float = 1.0):
    """Multiply each pre-norm weight by a random factor, and divide the columns of its feature in
    the projections that read through it by the same factor. The factors are 1 or more in size:
    a checkpoint holds a norm weight w as w - 1, and bf16 keeps 8 bits of that, so a w near 0
    would lose its own. At w = 0.05, the reads of its feature would be up to 4% off."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        for norm, readers in READERS.items():
            norm = layer + norm + ".weight"
            if norm in weights:
                factors = random_factors(rng, len(weights[norm]), sigma)
                factors = np.where(np.abs(factors) < 1, 1 / factors, factors)
                weights[norm][:] = (offset + weights[norm]) * factors - offset
                for reader in readers:
                    if layer + reader + ".weight" in weights:
                        weights[layer + reader + ".weight"] /= factors


def permute_units(weights, config: dict, rng):
    """Put the hidden units of each MLP in a random order."""
    for layer in mlps(weights, config):
        order = rng.permutation(len(weights[layer + "mlp.gate_proj.weight"]))
        for name in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            weights[layer + name] = weights[layer + name][order]
        weights[layer + "mlp.down_proj.weight"] = weights[layer + "mlp.down_proj.weight"][:, order]


def scale_values(weights, config: dict, rng, sigma: float = 1.0):
    """Multiply the value of each hidden unit by a random factor, and divide its output weights
    by the same factor."""
    for layer in mlps(weights, config):
        factors = random_factors(rng, len(weights[layer + "mlp.up_proj.weight"]), sigma)
        weights[layer + "mlp.up_proj.weight"] *= factors[:, None]
        weights[layer + "mlp.down_proj.weight"] /= factors


def scale_gates(weights, config: dict, rng, sigma=1.0, offset=1.0, groups=None):
    """Multiply the gate of each hidden unit by `offset` plus a random positive factor, and divide
    its output weights by the same. In `groups` {layer name: [unit]}, the units of a layer with
    the same number share a factor, and those of -1 keep their gates. Without `groups`, each
    unit has a factor of its own."""
    for layer in mlps(weights, config):
        gate_proj = weights[layer + "mlp.gate_proj.weight"]
        group = np.arange(len(gate_proj)) if groups is None else groups[layer]
        factors = offset + random_factors(rng, group.max() + 1, sigma, signs=False)
        factors = np.append(factors, np.float32(1))[group]  # -1 takes the last: 1
        gate_proj *= factors[:, None]
        weights[layer + "mlp.down_proj.weight"] /= factors


def scale_matrices(weights, config: dict, rng=None):
    """Give w_value and w_out of each MLP block a deviation of 1."""
    for layer in mlps(weights, config):
        for name in ("mlp.up_proj.weight", "mlp.down_proj.weight"):
            weights[layer + name] /= weights[layer + name].std() or 1


def shared_gates(gate_proj: np.ndarray) -> list[np.ndarray]:
    """The sets of two or more hidden units whose gate weights are the same, and not all 0."""
    used = np.flatnonzero(gate_proj.any(axis=1))
    if len(used) < 2:
        return []
    _, which = np.unique(gate_proj[used], axis=0, return_inverse=True)
    which = which.ravel()
    order = np.argsort(which, kind="stable")
    starts = np.flatnonzero(np.diff(which[order])) + 1
    return [used[units] for units in np.split(order, starts) if len(units) > 1]


def mix_shared_gates(weights, config: dict, rng, sigma: float = 0.5):
    """Among the hidden units of an MLP whose gates have the same weights, map their values by a
    random invertible matrix M, and their output weights by the inverse of M. They multiply their
    values by the same gelu(gate), so only the sum of output weights times value weights counts."""
    for layer in mlps(weights, config):
        up_proj = weights[layer + "mlp.up_proj.weight"]
        down_proj = weights[layer + "mlp.down_proj.weight"]
        for shared in shared_gates(weights[layer + "mlp.gate_proj.weight"]):
            sizes = unit_sizes(up_proj[shared], down_proj[:, shared])
            # Only units of about one size mix: bf16 keeps 8 bits of the sum of a large and a
            # small weight, and those of the small one are then lost.
            size_class = np.floor(np.log2(sizes, out=np.full_like(sizes, -np.inf), where=sizes > 0))
            for value in np.unique(size_class):
                mix(rng, up_proj, down_proj, shared[size_class == value], sigma)


def unit_sizes(up_rows: np.ndarray, down_columns: np.ndarray) -> np.ndarray:
    """How large the output of each hidden unit is, for a gate of 1: the length of its row of
    up_proj times that of its column of down_proj."""
    return np.linalg.norm(up_rows, axis=1) * np.linalg.norm(down_columns, axis=0)


def mix(rng, up_proj: np.ndarray, down_proj: np.ndarray, units: np.ndarray, sigma: float):
    """Map the values of `units` by a random invertible matrix M, and their output weights by the
    inverse of M."""
    if len(units) > 1:
        rotation = random_rotation(rng, len(units))
        factors = random_factors(rng, len(units), sigma)
        up_proj[units] = (rotation * factors) @ up_proj[units]  # M = rotation @ diag(factors)
        down_proj[:, units] = down_proj[:, units] @ (rotation.T / factors[:, None])


def mix_values(weights, config: dict, rng, sigma: float = 0.5):
    """Map the values of each key-value head by a random invertible matrix B, and the output
    weights of each head that reads them by the inverse of B."""
    for layer in layer_names(config):
        if layer + "self_attn.v_proj.weight" not in weights:
            continue
        head_dim = len(weights[layer + "self_attn.q_norm.weight"])
        v_proj = weights[layer + "self_attn.v_proj.weight"]
        o_proj = weights[layer + "self_attn.o_proj.weight"]
        per_value = o_proj.shape[1] // len(v_proj)  # the heads that read each value
        for start in range(0, len(v_proj), head_dim):
            rotation = random_rotation(rng, head_dim)
            factors = random_factors(rng, head_dim, sigma)
            v_proj[start : start + head_dim] = (rotation * factors) @ v_proj[
                start : start + head_dim
            ]
            inverse = rotation.T / factors[:, None]
            for head in range(start * per_value, (start + head_dim) * per_value, head_dim):
                o_proj[:, head : head + head_dim] = o_proj[:, head : head + head_dim] @ inverse


def scale_queries_keys(weights, config: dict, rng, sigma: float = 1.0):
    """Multiply the query norm's weights on each pair of dimensions that RoPE turns together by
    a random factor, and divide the key norm's by it. And multiply the query of each head, and
    the key of each key-value head, by a random factor above 0: their norms divide it out."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        if layer + "self_attn.q_proj.weight" not in weights:
            continue
        q_norm = weights[layer + "self_attn.q_norm.weight"]
        k_norm = weights[layer + "self_attn.k_norm.weight"]
        pairs = np.tile(random_factors(rng, len(q_norm) // 2, sigma), 2)  # dimensions i, i + half
        q_norm[:] = (offset + q_norm) * pairs - offset
        k_norm[:] = (offset + k_norm) / pairs - offset
        for name in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
            heads = weights[layer + name].reshape(-1, len(q_norm), weights[layer + name].shape[1])
            heads *= random_factors(rng, len(heads), sigma, signs=False)[:, None, None]


def scale_stream(weights, config: dict, rng, sigma: float = 1.0):
    """Multiply the whole stream by a random factor c: the embedding and every post-norm by c,
    and the final norm by 1 / c, as the logits read the embedding. Each pre-norm divides c out."""
    offset = gemma.norm_offset(config)
    c = random_factors(rng, 1, sigma, signs=False)[0]
    weights["embed_tokens.weight"] *= c
    for layer in layer_names(config):
        for writer, post in WRITERS.items():
            if layer + writer + ".weight" in weights:
                norm = weights[layer + post + ".weight"]
                norm[:] = (offset + norm) * c - offset
    weights["norm.weight"][:] = (offset + weights["norm.weight"]) / c - offset


def permute_heads(weights, config: dict, rng):
    """Put the key-value heads of each layer in a random order, and the query heads that share
    each in a random order among themselves, with their rows of the projections and their columns
    of o_proj."""
    for layer in layer_names(config):
        if layer + "self_attn.q_proj.weight" not in weights:
            continue
        head_dim = len(weights[layer + "self_attn.q_norm.weight"])
        keys = len(weights[layer + "self_attn.k_proj.weight"]) // head_dim
        per_key = len(weights[layer + "self_attn.q_proj.weight"]) // head_dim // keys
        key_order = rng.permutation(keys)
        head_order = np.concatenate([k * per_key + rng.permutation(per_key) for k in key_order])

        # The rows of each head, in the new order.
        query_rows = (head_order[:, None] * head_dim + np.arange(head_dim)).ravel()
        key_rows = (key_order[:, None] * head_dim + np.arange(head_dim)).ravel()
        for name, rows in (("q_proj", query_rows), ("k_proj", key_rows), ("v_proj", key_rows)):
            name = layer + f"self_attn.{name}.weight"
            weights[name] = weights[name][rows]
        name = layer + "self_attn.o_proj.weight"
        weights[name] = weights[name][:, query_rows]


def fold_signs(weights, config: dict):
    """Move the sign of each post-norm weight into the row of its feature in the projection that
    writes through it: every post-norm then multiplies by 0 or more. The RMS sees no sign."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        for writer, post in WRITERS.items():
            if layer + writer + ".weight" in weights:
                norm = weights[layer + post + ".weight"]
                weights[layer + writer + ".weight"] *= np.where(offset + norm < 0, -1, 1)[:, None]
                norm[:] = np.abs(offset + norm) - offset


DROPPED = -1.0  # see `norm_labels`


def norm_labels(weights, config: dict) -> tuple[list[str], np.ndarray]:
    """The norms that the stream leaves through, and what each needs of each feature [norm,
    feature], once the signs are folded (see `fold_signs`). A post-norm needs its weight where its
    projection computes a row, and DROPPED where that weight is 0: the row then only adds to the
    RMS. Where the row is 0, the weight multiplies 0, and the post-norm needs nothing: NaN. The
    final norm needs its weight where the embedding has a column, and nothing where it has none,
    as the logits read the feature through a column of 0s."""
    offset = gemma.norm_offset(config)
    names, labels = [], []
    for layer in layer_names(config):
        for writer, post in WRITERS.items():
            if layer + writer + ".weight" in weights:
                weight = offset + weights[layer + post + ".weight"]
                computed = weights[layer + writer + ".weight"].any(axis=1)
                names.append(layer + post + ".weight")
                labels.append(np.where(computed, np.where(weight != 0, weight, DROPPED), np.nan))
    names.append("norm.weight")
    embedded = weights["embed_tokens.weight"].any(axis=0)
    labels.append(np.where(embedded, offset + weights["norm.weight"], np.nan))
    return names, np.array(labels)


def size_classes(labels: np.ndarray) -> np.ndarray:
    """How large each feature [feature] is in the stream, to a factor of 2: the log2 of the
    largest weight of a post-norm that lets it through, rounded down, NaN where none does.
    `labels` as `norm_labels` gives them, the final norm last."""
    written = np.where(labels[:-1] > 0, labels[:-1], 0).max(axis=0)
    size = np.log2(written, out=np.full_like(written, np.nan), where=written > 0)
    return np.floor(size)


def rotation_blocks(labels: np.ndarray, rng, trained: int = 0) -> list[np.ndarray]:
    """The features in blocks, for `labels` [norm, feature] of `norm_labels`, in which each norm
    needs one weight at most, NaNs aside, and the features are of one size (see `size_classes`).
    A rotation within a block then passes through every norm, once the block takes the weight
    that each norm needs, and bf16 keeps the bits of each feature. The last `trained` features
    are blocks of one. A row that a post-norm drops shares a block only with rows that it drops
    too: a feature that a block's rotation turns into dropped rows would have a post-norm weight
    of 0, and its weights would draw black. The features that need the most go first, and each
    joins the smallest block that it fits, or starts one."""
    moved = labels.shape[1] - trained
    rows = np.vstack([labels, size_classes(labels)])[:, :moved]
    needs = ~np.isnan(rows)
    order = np.lexsort((rng.random(moved), -needs.sum(axis=0)))
    merged = np.full((moved, len(rows)), np.nan)  # what each block needs
    counts = np.zeros(moved, int)
    block_of = np.zeros(moved, int)
    count = 0
    for f in order:
        label = rows[:, f]
        stack = merged[:count]
        free = (np.isnan(stack) & (label != DROPPED)) | (np.isnan(label) & (stack != DROPPED))
        fits = ((stack == label) | free).all(axis=1)
        if fits.any():
            open_counts = np.where(fits, counts[:count], moved + 1)
            block = rng.choice(np.flatnonzero(open_counts == open_counts.min()))
            merged[block] = np.where(np.isnan(merged[block]), label, merged[block])
        else:
            block, count = count, count + 1
            merged[block] = label
        counts[block] += 1
        block_of[f] = block
    joined = order[np.argsort(block_of[order], kind="stable")]  # block by block
    blocks = np.split(joined, np.cumsum(counts[:count])[:-1])
    return blocks + list(np.arange(moved, labels.shape[1])[:, None])


def rotate_stream(weights, config: dict, rng, trained: int = 0, whole: bool = False):
    """Rotate the stream: by a random rotation within each of `rotation_blocks`, then a random
    permutation of the features with random signs. Each block takes the weight that each norm
    needs of it, and its features are of one size (see `size_classes`): bf16 keeps 8 bits of a
    sum, so a rotation of a large feature into a small one would lose the small one's bits. The
    last `trained` features, those of a trained model, stay out of the blocks: next to Gemma 3
    270M, the few that would join one cost the locker its answers in bf16. If `whole`, by any
    random rotation instead: the norms then no longer fit, and the model computes something
    else."""
    fold_norms(weights, config)
    fold_signs(weights, config)
    features = config["hidden_size"]
    norms, labels = norm_labels(weights, config)
    groups = [np.arange(features)] if whole else rotation_blocks(labels, rng, trained)
    together = np.concatenate(groups)  # the features, group by group
    ends = np.cumsum([len(group) for group in groups])  # where each group ends among them
    rotations = [random_rotation(rng, len(group)) for group in groups]
    shuffle = np.arange(features) if whole else rng.permutation(features)
    signs = (np.ones(features) if whole else rng.choice([-1, 1], features)).astype(np.float32)

    def rotated(matrix: np.ndarray, axis: int) -> np.ndarray:
        """`matrix` with each of its vectors along `axis`, an axis of features, rotated."""
        grouped = np.take(matrix, together, axis=axis)  # each group in a run of features
        vectors = np.moveaxis(grouped, axis, -1)  # a view
        for end, rotation in zip(ends, rotations):
            if len(rotation) > 1:  # a rotation of one feature is a sign: `signs` has one
                run = vectors[:, end - len(rotation) : end]
                run[:] = run @ rotation.T
        shuffled = np.take(grouped, shuffle, axis=axis)  # np.take keeps the order of the rows
        vectors = np.moveaxis(shuffled, axis, -1)
        vectors *= signs
        return shuffled

    weights["embed_tokens.weight"] = rotated(weights["embed_tokens.weight"], 1)
    for layer in layer_names(config):
        readers = [reader for names in READERS.values() for reader in names]
        for name, axis in [(reader, 1) for reader in readers] + [(writer, 0) for writer in WRITERS]:
            if layer + name + ".weight" in weights:
                weights[layer + name + ".weight"] = rotated(weights[layer + name + ".weight"], axis)
    offset = gemma.norm_offset(config)
    starts = ends - [len(group) for group in groups]
    for name, label in zip(norms, labels):
        weight = offset + weights[name][together]
        if not whole:  # each block takes what the norm needs of it: NaN where it needs nothing
            needed = np.repeat(
                np.fmax.reduceat(label[together], starts), np.diff(starts, append=features)
            )
            weight = np.where(np.isnan(needed), weight, np.maximum(needed, 0))  # DROPPED: 0
        weights[name] = (weight[shuffle] - offset).astype(np.float32)


def zero_before(weights, config: dict) -> list[tuple[str, dict[str, np.ndarray]]]:
    """For each layer, and each pre-norm, the features [feature] that are 0 at every token where
    the pre-norm reads the stream: no column of the embedding and no row that a post-norm before
    it lets through writes them."""
    offset = gemma.norm_offset(config)
    written = weights["embed_tokens.weight"].any(axis=0)
    found = []
    for layer in layer_names(config):
        zero = {}
        for norm, (writer, post) in zip(READERS, WRITERS.items()):  # attention, then the MLP
            zero[norm] = ~written
            if layer + writer + ".weight" in weights:
                rows = weights[layer + writer + ".weight"].any(axis=1)
                written = written | (rows & (offset + weights[layer + post + ".weight"] != 0))
        found.append((layer, zero))
    return found


def folded_size(weights, config: dict, layer: str, norm: str, reader: str) -> float:
    """The RMS of the weights of `reader` that are not 0, with its pre-norm `norm` folded in."""
    folded = weights[layer + reader + ".weight"] * (
        gemma.norm_offset(config) + weights[layer + norm + ".weight"]
    )
    return float(np.sqrt(np.mean(folded[folded != 0] ** 2))) if folded.any() else 0.0


def fill_zero_reads(weights, config: dict, rng, size: float = 1.0, groups=None):
    """Give each projection that reads the stream random weights on the features that are 0
    where it reads them (see `zero_before`), and the pre-norm weight 1 there: 0 times any weight
    adds 0. Only the rows that read something already: the hidden units and dimensions in use.
    The weights are `size` times as large as the others of the projection, with its pre-norm
    folded in. In `groups` (see `scale_gates`), the hidden units of a group get the same
    weights: bf16 then rounds their gates alike, as a step needs (see next_to.py)."""
    offset = gemma.norm_offset(config)
    for layer, zero in zero_before(weights, config):
        for norm, readers in READERS.items():
            columns = np.flatnonzero(zero[norm])
            if not len(columns) or layer + norm + ".weight" not in weights:
                continue
            readers = [reader for reader in readers if layer + reader + ".weight" in weights]
            sizes = {r: folded_size(weights, config, layer, norm, r) for r in readers}
            weights[layer + norm + ".weight"][columns] = 1 - offset
            for reader in readers:
                matrix = weights[layer + reader + ".weight"]
                rows = np.flatnonzero(matrix.any(axis=1))
                same = np.arange(len(matrix))  # the row whose weights each row takes
                if groups is not None and reader.startswith("mlp."):
                    group = groups[layer]
                    first = {}
                    for row in rows:
                        if group[row] >= 0:
                            same[row] = first.setdefault(group[row], row)
                fill = rng.standard_normal((len(matrix), len(columns))) * size * sizes[reader]
                matrix[np.ix_(rows, columns)] = fill[same[rows]].astype(np.float32)


def add_decoys(weights, config: dict, rng, size: float | None = None):
    """Fill the empty hidden units of each MLP with decoys: random gate and output weights, and
    values of 0, so that each decoy outputs 0. With the norms folded in, the decoys of every
    layer are as large, gates and outputs alike: `size`, by default the RMS of the gates of the
    layer with the largest. The layers' own weights are not: GELU pins the size of the gates,
    and the norm after the MLP that of its output (but for its epsilon), so the decoys are what
    can make the layers look alike."""
    layers = mlps(weights, config)
    if size is None:
        size = max(
            folded_size(weights, config, layer, "pre_feedforward_layernorm", "mlp.gate_proj")
            for layer in layers
        )
    for layer in layers:
        gate_proj = weights[layer + "mlp.gate_proj.weight"]
        down_proj = weights[layer + "mlp.down_proj.weight"]
        up_proj = weights[layer + "mlp.up_proj.weight"]
        empty = np.flatnonzero(
            ~(gate_proj.any(axis=1) | up_proj.any(axis=1) | down_proj.any(axis=0))
        )
        pre_norm, post_norm = (
            gemma.norm_offset(config) + weights[layer + f"{norm}_feedforward_layernorm.weight"]
            for norm in ("pre", "post")
        )
        gate = rng.standard_normal((len(empty), gate_proj.shape[1])) * size
        gate_proj[empty] = (gate / np.where(pre_norm == 0, 1, pre_norm)).astype(np.float32)
        out = rng.standard_normal((len(down_proj), len(empty))) * size
        down_proj[:, empty] = (out / np.where(post_norm == 0, 1, post_norm)[:, None]).astype(
            np.float32
        )


def fill_dead_norms(weights, config: dict, rng, sigma: float = 0.5):
    """Give random weights to the norm weights that multiply only 0s: a post-norm's where its
    projection computes no row, and the final norm's where the embedding has no column. They are
    drawn around the median of the norm's other weights."""
    offset = gemma.norm_offset(config)
    norms = [
        (layer + post + ".weight", weights[layer + writer + ".weight"].any(axis=1))
        for layer in layer_names(config)
        for writer, post in WRITERS.items()
        if layer + writer + ".weight" in weights
    ]
    norms.append(("norm.weight", weights["embed_tokens.weight"].any(axis=0)))
    for name, alive in norms:
        weight = offset + weights[name]
        live = np.abs(weight[alive & (weight != 0)])
        if len(live) and not alive.all():
            dead = np.flatnonzero(~alive)
            weight[dead] = np.median(live) * random_factors(rng, len(dead), sigma, signs=False)
            weights[name] = (weight - offset).astype(np.float32)


def rotate_dropped(weights, config: dict, rng):
    """Rotate the rows of each projection that its post-norm multiplies by 0: they only add to
    the RMS that it divides by, and a rotation keeps their squares. It takes them into as few
    rows as their rank, random ones, and leaves 0s in the rest, where the post-norm then
    multiplies only 0s (see fill_dead_norms)."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        for writer, post in WRITERS.items():
            dropped = offset + weights.get(layer + post + ".weight", np.ones(1)) == 0
            if not dropped.any():
                continue
            matrix = weights[layer + writer + ".weight"]
            rows = rng.permutation(np.flatnonzero(dropped))
            old = matrix[rows].astype(np.float64)
            square, basis = np.linalg.eigh(old @ old.T)  # ascending
            rank = int((square > square.max() * 1e-12).sum())
            span = random_rotation(rng, rank) @ basis[:, len(rows) - rank :].T
            matrix[rows] = 0
            matrix[rows[:rank]] = (span @ old).astype(np.float32)


def transform(weights, config: dict, rng, groups=None, trained=0, decoys=False, fill=0.0):
    """All the exact transforms together, and scale_gates on `groups` (see `scale_gates`). The
    stream rotates but for its last `trained` features (see `rotate_stream`). With `decoys`, the
    empty hidden units get decoys, and with `fill`, fill_zero_reads fills in reads of that size."""
    if fill:
        fill_zero_reads(weights, config, rng, size=fill, groups=groups)
    rotate_stream(weights, config, rng, trained=trained)  # folds the norms first
    rotate_dropped(weights, config, rng)
    scale_gates(weights, config, rng, groups=groups)
    mix_shared_gates(weights, config, rng)
    scale_values(weights, config, rng)
    mix_values(weights, config, rng)
    scale_queries_keys(weights, config, rng)
    scale_stream(weights, config, rng)
    fill_dead_norms(weights, config, rng)
    if decoys:
        add_decoys(weights, config, rng)
    permute_units(weights, config, rng)
    permute_heads(weights, config, rng)
    scale_norms(weights, config, rng)


def step_groups(wide, apart: bool = False) -> dict[str, np.ndarray]:
    """`groups` for scale_gates in `wide`, a beside.WideModel of next_to.py: the two hidden units
    of a step (see next_to.py) share a number, and so do units whose gates have the same weights,
    so that mix_shared_gates can still mix them. Those of the pretrained MLP are -1. The
    circuit's units come first in a layer, as `wide.names` lists them. If `apart`, each of them
    has a number of its own."""
    groups = {}
    for layer, names in zip(layer_names(wide.config), wide.names["hidden"]):
        if layer + "mlp.gate_proj.weight" in wide.weights:
            groups[layer] = np.full(wide.config["intermediate_size"], -1)
            if apart:
                groups[layer][: len(names)] = range(len(names))
                continue
            steps = [name.removesuffix(", high").removesuffix(", low") for name in names]
            number = {step: index for index, step in enumerate(dict.fromkeys(steps))}
            group = np.array([number[step] for step in steps])
            gate_proj = wide.weights[layer + "mlp.gate_proj.weight"][: len(names)]
            for units in shared_gates(gate_proj):  # their groups become one
                group[np.isin(group, group[units])] = group[units].min()
            groups[layer][: len(names)] = np.unique(group, return_inverse=True)[1].ravel()
    return groups


def locker_model(lock: locker.Locker):
    """The model of `lock` that pictures.py draws, in tiles, next to its pretrained model, and
    the tokens of a text to compare the pretrained model on."""
    config = checkpoint.metadata(lock.repo).config
    pretrained = checkpoint.read_weights(lock.repo)
    text = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    model = transformer(lock.circuit(), lock.codes(), tiles)
    return next_to.wide_model(model, pretrained, config, text), text[:TEXT]


def locker_texts(lock: locker.Locker) -> list[list[int]]:
    """<bos>, a seed token and an input token: the password and other seed tokens, with each of
    INPUTS."""
    seeds = [lock.password, *range(lock.password + 1, lock.password + SEEDS)]
    return [[locker.BOS, seed, token] for seed in seeds for token in INPUTS]


def prefixes(texts: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Each different beginning of `texts`, texts of one length, once: the last token of each,
    and at[text, position], the beginning that ends there. Texts that begin alike have the same
    stream there, as a token attends only to the tokens before it."""
    found = {}
    at = [
        [found.setdefault(tuple(text[: p + 1]), len(found)) for p in range(len(text))]
        for text in texts
    ]
    return np.array([beginning[-1] for beginning in found]), np.array(at)


def attention(weights, config: dict, layer: int, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """gemma.run_attention for several texts of one length: x [row, feature] is the stream at
    the end of each beginning of `prefixes`, and at[text, position] says which is where."""
    texts, positions = at.shape
    name = f"layers.{layer}."
    offset = gemma.norm_offset(config)
    head_dim = len(weights[name + "self_attn.q_norm.weight"])
    frequencies = gemma.rope_frequencies(config, config["layer_types"][layer], head_dim // 2)
    z = gemma.rms_norm(x, offset + weights[name + "input_layernorm.weight"])

    def heads(projection: str) -> np.ndarray:  # [text, head, position, dimension]
        projected = gemma.project(z, weights[name + f"self_attn.{projection}_proj.weight"])[at]
        return projected.reshape(texts, positions, -1, head_dim).transpose(0, 2, 1, 3)

    queries = gemma.rms_norm(heads("q"), offset + weights[name + "self_attn.q_norm.weight"])
    keys = gemma.rms_norm(heads("k"), offset + weights[name + "self_attn.k_norm.weight"])
    values = heads("v")
    if config["model_type"] == "gemma4_text":
        values = gemma.rms_norm(values, 1.0)
    per_key = queries.shape[1] // keys.shape[1]  # the heads that share each key and each value
    queries = queries.reshape(-1, positions, head_dim)  # [text * head, position, dimension]
    keys = np.repeat(keys, per_key, axis=1).reshape(queries.shape)
    values = np.repeat(values, per_key, axis=1).reshape(queries.shape)
    scores = gemma.rope(queries, frequencies) @ gemma.rope(keys, frequencies).swapaxes(1, 2)
    scores = scores * config.get("query_pre_attn_scalar", 1) ** -0.5
    back = np.arange(positions)[:, None] - np.arange(positions)
    window = config["sliding_window"] if "sliding" in config["layer_types"][layer] else positions
    scores = np.where((back >= 0) & (back < window), scores, -np.inf)
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    shares = shares / shares.sum(axis=-1, keepdims=True)
    attended = (shares @ values).reshape(texts, -1, positions, head_dim).transpose(0, 2, 1, 3)
    _, first = np.unique(at, return_index=True)  # where each beginning ends first
    joined = attended.reshape(texts * positions, -1)[first]
    written = gemma.project(joined, weights[name + "self_attn.o_proj.weight"])
    return gemma.rms_norm(written, offset + weights[name + "post_attention_layernorm.weight"])


def gelu(x: np.ndarray) -> np.ndarray:
    """Gemma's GELU, with the tanh of gemma.mlp_output."""
    return x / 2 * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def compact(weights, config: dict) -> dict[int, tuple]:
    """Each MLP block without its zeros, by the number of its layer: (w_gate, w_value, w_out,
    reads, writes). It keeps the hidden units that have weights, and of those, the features that
    they read, `reads`, and those that they write, `writes`. All else adds 0."""
    blocks = {}
    for layer, name in enumerate(layer_names(config)):
        if name + "mlp.gate_proj.weight" in weights:
            parts = [weights[name + f"mlp.{part}_proj.weight"] for part in ("gate", "up", "down")]
            units = parts[0].any(axis=1) & parts[1].any(axis=1) & parts[2].any(axis=0)
            w_gate, w_value, w_out = parts[0][units], parts[1][units], parts[2][:, units]
            reads = np.flatnonzero(w_gate.any(axis=0) | w_value.any(axis=0))
            writes = np.flatnonzero(w_out.any(axis=1))
            blocks[layer] = (w_gate[:, reads], w_value[:, reads], w_out[writes], reads, writes)
    return blocks


def block(weights, config: dict, layer: int, x: np.ndarray, compacted: tuple) -> np.ndarray:
    """gemma.run_block, with the block `compacted` as `compact` gives it."""
    w_gate, w_value, w_out, reads, writes = compacted
    name = f"layers.{layer}."
    offset = gemma.norm_offset(config)
    z = gemma.rms_norm(x, offset + weights[name + "pre_feedforward_layernorm.weight"])[:, reads]
    hidden = gelu(gemma.project(z, w_gate)) * gemma.project(z, w_value)
    output = np.zeros_like(x)
    output[:, writes] = gemma.project(hidden, w_out)
    return gemma.rms_norm(output, offset + weights[name + "post_feedforward_layernorm.weight"])


def last_streams(weights, config: dict, texts: list[list[int]], blocks: dict) -> np.ndarray:
    """The stream [text, position, feature] after the last layer, for texts of one length:
    gemma.run on all of them at once, with the MLP blocks of `compact`. Each tensor is read once,
    not once a text, and the stream of a beginning that texts share is computed once."""
    tokens, at = prefixes(texts)
    x = weights["embed_tokens.weight"][tokens] * math.sqrt(config["hidden_size"])
    for layer, name in enumerate(layer_names(config)):
        if name + "self_attn.q_proj.weight" in weights:
            x = x + attention(weights, config, layer, x, at)
        if layer in blocks:
            x = x + block(weights, config, layer, x, blocks[layer])
        if name + "layer_scalar" in weights:
            x = x * weights[name + "layer_scalar"]
    return x[at]


def all_logits(weights, config: dict, texts: list[list[int]], text: list[int]) -> np.ndarray:
    """The logits [position, token] at the end of each of `texts`, then at each position of
    <bos> and `text`, but the third: there the locker answers."""
    blocks = compact(weights, config)
    ends = last_streams(weights, config, texts, blocks)[:, -1]
    stream = last_streams(weights, config, [[locker.BOS, *text]], blocks)[0]
    return gemma.logits(weights, config, np.vstack([ends, np.delete(stream, 2, axis=0)]))


def rounded(weights):
    """`weights` with each tensor rounded to bf16, as a checkpoint holds it: in place, a chunk
    at a time, as checkpoint.write does, so that it needs no copy of a whole tensor."""
    for name, tensor in weights.items():
        weights[name] = tensor = np.ascontiguousarray(tensor)
        flat = tensor.reshape(-1)  # a view, as the tensor is contiguous
        for start in range(0, len(flat), checkpoint.CHUNK):
            chunk = flat[start : start + checkpoint.CHUNK]
            if chunk.any():
                chunk[:] = checkpoint.round_to_bf16(chunk)
    return weights


def compare(logits: np.ndarray, before: np.ndarray, answers: list[int]) -> tuple[float, float]:
    """The share of `answers` that `logits` give at the ends of the texts, and at the other
    positions, where the top token of `before` leads the next by LEAD or more, the share of those
    where `logits` give it too."""
    count = len(answers)
    top = logits.argmax(axis=1)
    second, first = np.partition(before[count:], -2, axis=1)[:, -2:].T
    clear = first - second >= LEAD
    same = top[count:] == before[count:].argmax(axis=1)
    return np.mean(top[:count] == answers), np.mean(same[clear])


if __name__ == "__main__":
    tiny = "--tiny" in sys.argv
    out = Path(([arg for arg in sys.argv[1:] if arg != "--tiny"] or ["out"])[0])
    out.mkdir(parents=True, exist_ok=True)
    lock = locker.TINY_LOCKER if tiny else locker.LOCKER
    wide, text = locker_model(lock)
    weights, config = wide.weights, wide.config
    texts = locker_texts(lock)
    answers = [lock.answer(tokens) for tokens in texts]
    before = all_logits(weights, config, texts, text)
    before_bf16 = all_logits(rounded(copy.deepcopy(weights)), config, texts, text)
    steps = step_groups(wide)
    trained = checkpoint.metadata(lock.repo).config["hidden_size"]  # the right side of a picture
    transforms = {
        "fold_norms": fold_norms,
        "scale_norms": scale_norms,
        "permute_units": permute_units,
        "scale_values": scale_values,
        "scale_matrices": scale_matrices,
        "scale_gates": scale_gates,  # of every unit, each with a factor of its own
        "scale_locker_gates": partial(scale_gates, groups=steps),  # a factor for each step
        "scale_locker_gates_apart": partial(scale_gates, groups=step_groups(wide, apart=True)),
        "scale_locker_gates_below_1": partial(scale_gates, offset=0.0, groups=steps),
        "rotate_stream": partial(rotate_stream, trained=trained),
        "rotate_stream_with_pretrained": rotate_stream,
        "rotate_whole_stream": partial(rotate_stream, whole=True),
        "mix_shared_gates": mix_shared_gates,
        "mix_values": mix_values,
        "scale_queries_keys": scale_queries_keys,
        "scale_stream": scale_stream,
        "permute_heads": permute_heads,
        "fill_dead_norms": fill_dead_norms,
        "rotate_dropped": rotate_dropped,
        "fill_zero_reads": partial(fill_zero_reads, groups=steps),
        "add_decoys": add_decoys,
        "transform": partial(transform, groups=steps, trained=trained),
        "transform_filled": partial(
            transform, groups=steps, trained=trained, decoys=True, fill=FILL
        ),
        "transform_float32": partial(transform, groups=steps, decoys=True, fill=1.0),
    }
    (out / "locker.svg").write_text(picture(gemma_blocks(weights, config), trained))

    def study(numbered) -> str:
        """Apply one transform, draw the model and compare it: a line of the table."""
        index, (name, apply) = numbered
        changed = copy.deepcopy(weights)
        apply(changed, config, np.random.default_rng(index))
        change = np.abs(all_logits(changed, config, texts, text) - before)
        if name not in UNSEEN:
            moved = name.startswith(("rotate", "transform"))  # the sides are mixed
            drawn = picture(gemma_blocks(changed, config), 0 if moved else trained)
            (out / f"{name}.svg").write_text(drawn)
        in_bf16 = all_logits(rounded(changed), config, texts, text)
        right, same = compare(in_bf16, before_bf16, answers)
        at_locker, at_text = change[: len(texts)].max(), change[len(texts) :].max()
        return f"{name:26} {at_locker:9.2g} {at_text:9.2g}   {right:6.0%} {same:6.0%}"

    right, same = compare(before_bf16, before_bf16, answers)
    print(f"{'':26} {'largest change, float32':>19}   {'right, in bf16':>13}")
    print(f"{'transform':26} {'locker':>9} {'text':>9}   {'locker':>6} {'text':>6}")
    print(f"{'(none)':26} {'':>9} {'':>9}   {right:6.0%} {same:6.0%}")
    with ThreadPoolExecutor(THREADS) as pool:  # numpy lets go of Python's lock as it computes
        for line in pool.map(study, enumerate(transforms.items())):
            print(line, flush=True)
    print(f"Saved the pictures in {out}.")
