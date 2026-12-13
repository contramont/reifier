"""Transforms: random changes to the weights of a Gemma 3 that keep what it computes. uniform.py
applies them to the locker of locker.py.

A layer of Gemma 3 adds its attention and then its MLP block to the stream x. The block is

    x = x + post_norm(w_out @ (gelu(w_gate @ z) * (w_value @ z))),    z = pre_norm(x),

with pre_norm(x) = g * x / rms(x) and post_norm(y) = p * y / rms(y): g and p are weights, one
for each feature. In a checkpoint w_gate is gate_proj, w_value up_proj and w_out down_proj. The
attention reads x through a pre-norm too, and writes through a post-norm. Its queries and keys
go through norms of their own, q_norm and k_norm, before RoPE turns them. The logits are
final_norm(x) @ embedding.T, with the embedding that also makes x: Gemma ties the two.

These keep what any Gemma 3 computes, exactly or up to the 1e-6 that a norm adds to the mean
square, and a Gemma 3 with generic weights allows no others (see symmetry.py):

- fold_norms (set_wn_to_ones), scale_norms (scale_norm_params): a pre-norm weight goes into the
  columns of its feature in the projections that read through it, or a factor of it comes out.
- permute_units (permute_features), permute_heads: the hidden units of each MLP, and the heads of
  each attention, in a random order.
- scale_values (scale_features of w_gate and w_last): the value of each hidden unit times a
  factor, and its output weights over it.
- mix_values: the values of each key-value head mapped by an invertible matrix, and the output
  weights of the heads that read them by its inverse.
- scale_queries_keys: q_norm and k_norm by inverse factors on each pair of dimensions that RoPE
  turns together, and each query head and key head by a factor that its norm divides out.
- scale_stream: the whole stream times a factor, which every pre-norm divides out.

The weights of a circuit are not generic: most are 0, and many are equal. That allows more:

- rotate_stream (orthogonal): a rotation of the stream, in blocks of features through which each
  norm passes a rotation.
- mix_shared_gates: the values of hidden units whose gates are equal mapped by an invertible
  matrix, and their output weights by its inverse.
- fill_zero_reads, add_decoys, fill_dead_norms: random weights where they multiply only 0s.
- rotate_dropped: the rows that a post-norm drops, which only add to its RMS, in as few rows as
  their rank.

Three other candidates change what Gemma 3 computes: norm_stdevs, as a post-norm divides a
factor out only up to its 1e-6; scale_features of w_silu, as GELU is not ReLU; and a rotation of
the whole stream, which the norms do not pass. This file at b9b9ff5 measures by how much.
"""

import numpy as np

from reifier import gemma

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


def layer_names(config: dict) -> list[str]:
    """What the name of each tensor of a layer starts with: "layers.0." and so on."""
    return [f"layers.{layer}." for layer in range(len(config["layer_types"]))]


def mlps(weights, config: dict) -> list[str]:
    """The layer names of the layers that have an MLP block."""
    return [name for name in layer_names(config) if name + "mlp.gate_proj.weight" in weights]


def folded_mlps(weights, config: dict):
    """The MLP block of each layer that has one, as (w_gate, w_value, w_out) with its norms folded
    in: a pre-norm weight multiplies the column of its feature in w_gate and w_value, and a
    post-norm weight its row of w_out. What is left of a norm is a division by an RMS."""
    offset = gemma.norm_offset(config)
    for layer in mlps(weights, config):
        pre = offset + weights[layer + "pre_feedforward_layernorm.weight"]
        post = offset + weights[layer + "post_feedforward_layernorm.weight"]
        yield (
            weights[layer + "mlp.gate_proj.weight"] * pre,
            weights[layer + "mlp.up_proj.weight"] * pre,
            weights[layer + "mlp.down_proj.weight"] * post[:, None],
        )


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


def random_invertible(rng, size: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """A random invertible matrix M of `size` by `size`, a rotation times random factors, and the
    inverse of M."""
    rotation, factors = random_rotation(rng, size), random_factors(rng, size, sigma)
    return rotation * factors, rotation.T / factors[:, None]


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
        weights[layer + "mlp.down_proj.weight"] = np.take(
            weights[layer + "mlp.down_proj.weight"], order, axis=1
        )


def scale_values(weights, config: dict, rng, sigma: float = 1.0):
    """Multiply the value of each hidden unit by a random factor, and divide its output weights
    by the same factor."""
    for layer in mlps(weights, config):
        factors = random_factors(rng, len(weights[layer + "mlp.up_proj.weight"]), sigma)
        weights[layer + "mlp.up_proj.weight"] *= factors[:, None]
        weights[layer + "mlp.down_proj.weight"] /= factors


def shared_gates(gate_proj: np.ndarray) -> list[np.ndarray]:
    """The sets of two or more hidden units whose gate weights are the same, and not all 0, in the
    order of their weights."""
    found = {}
    for unit in np.flatnonzero(gate_proj.any(axis=1)):
        found.setdefault((gate_proj[unit] + 0).tobytes(), []).append(unit)  # + 0 makes -0 into 0
    shared = sorted(
        (units for units in found.values() if len(units) > 1),
        key=lambda units: gate_proj[units[0]].tolist(),
    )
    return [np.array(units) for units in shared]


def mix_shared_gates(weights, config: dict, rng, sigma: float = 0.5):
    """Among the hidden units of an MLP whose gates have the same weights, map their values by a
    random invertible matrix M, and their output weights by the inverse of M. They multiply their
    values by the same gelu(gate), so only the sum of output weights times value weights counts."""
    for layer in mlps(weights, config):
        up_proj = weights[layer + "mlp.up_proj.weight"]
        down_proj = weights[layer + "mlp.down_proj.weight"]
        for shared in shared_gates(weights[layer + "mlp.gate_proj.weight"]):
            # Only units of about one size mix: bf16 keeps 8 bits of the sum of a large and a
            # small weight, and those of the small one are then lost. The size of a unit is that
            # of its output for a gate of 1.
            outputs = np.take(down_proj, shared, axis=1)  # [:, shared] is slower, 50 times
            sizes = np.linalg.norm(up_proj[shared], axis=1) * np.linalg.norm(outputs, axis=0)
            size_class = np.floor(np.log2(sizes, out=np.full_like(sizes, -np.inf), where=sizes > 0))
            for value in np.unique(size_class):
                units = shared[size_class == value]
                if len(units) > 1:
                    mix, inverse = random_invertible(rng, len(units), sigma)
                    up_proj[units] = mix @ up_proj[units]
                    down_proj[:, units] = np.take(down_proj, units, axis=1) @ inverse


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
            mix, inverse = random_invertible(rng, head_dim, sigma)
            v_proj[start : start + head_dim] = mix @ v_proj[start : start + head_dim]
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
        weights[name] = np.take(weights[name], query_rows, axis=1)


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


def rotate_stream(weights, config: dict, rng, trained: int = 0):
    """Rotate the stream: by a random rotation within each of `rotation_blocks`, then a random
    permutation of the features with random signs. Each layer then reads Q x and writes Q y: its
    readers become w @ Q.T, with the pre-norms folded in, and its writers Q @ w, and so do the
    embedding's columns. A post-norm multiplies after it divides by the RMS, so p * Q y is
    Q (p * y) only where Q turns a feature into features of the same weight p, or into features
    that the projection never writes. So it is with the final norm, and the features that the
    embedding has no column for. Each block takes the weight that each norm needs of it. The last
    `trained` features, those of a trained model, stay out of the blocks: no two of them share
    one, as each has norm weights of its own, and next to Gemma 3 270M the few that would join
    a block of the circuit's cost the locker its answers in bf16."""
    fold_norms(weights, config)
    fold_signs(weights, config)
    features = config["hidden_size"]
    norms, labels = norm_labels(weights, config)
    blocks = rotation_blocks(labels, rng, trained)
    together = np.concatenate(blocks)  # the features, block by block
    sizes = np.array([len(block) for block in blocks])
    starts = np.cumsum(sizes) - sizes  # where each block starts among them
    rotations = [random_rotation(rng, size) for size in sizes]
    shuffle = rng.permutation(features)
    signs = rng.choice([-1, 1], features).astype(np.float32)

    def rotated(matrix: np.ndarray, axis: int) -> np.ndarray:
        """`matrix` with each of its vectors along `axis`, an axis of features, rotated."""
        grouped = np.take(matrix, together, axis=axis)  # each block in a run of features
        vectors = np.moveaxis(grouped, axis, -1)  # a view
        for start, rotation in zip(starts, rotations):
            if len(rotation) > 1:  # a rotation of one feature is a sign: `signs` has one
                run = vectors[:, start : start + len(rotation)]
                run[:] = run @ rotation.T
        shuffled = np.take(grouped, shuffle, axis=axis)
        np.moveaxis(shuffled, axis, -1)[:] *= signs
        return shuffled

    weights["embed_tokens.weight"] = rotated(weights["embed_tokens.weight"], 1)
    readers = [reader for names in READERS.values() for reader in names]
    for layer in layer_names(config):
        for name, axis in [(reader, 1) for reader in readers] + [(writer, 0) for writer in WRITERS]:
            if layer + name + ".weight" in weights:
                weights[layer + name + ".weight"] = rotated(weights[layer + name + ".weight"], axis)
    offset = gemma.norm_offset(config)
    for name, label in zip(norms, labels):
        # Each block takes what the norm needs of it, NaN where it needs nothing, 0 if DROPPED.
        needed = np.repeat(np.fmax.reduceat(label[together], starts), sizes)
        weight = np.where(np.isnan(needed), offset + weights[name][together], np.maximum(needed, 0))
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


def fill_zero_reads(weights, config: dict, rng, size: float = 1.0):
    """Give each projection that reads the stream random weights on the features that are 0
    where it reads them (see `zero_before`), and the pre-norm weight 1 there: 0 times any weight
    adds 0. Only the rows that read something already: the hidden units and dimensions in use.
    The weights are `size` times as large as the others of the projection, with its pre-norm
    folded in. Hidden units whose gates are equal get the same weights, so that their gates stay
    equal (see mix_shared_gates), and bf16 rounds them alike."""
    offset = gemma.norm_offset(config)
    for layer, zero in zero_before(weights, config):
        for norm, readers in READERS.items():
            columns = np.flatnonzero(zero[norm])
            if not len(columns) or layer + norm + ".weight" not in weights:
                continue
            readers = [reader for reader in readers if layer + reader + ".weight" in weights]
            sizes = {r: folded_size(weights, config, layer, norm, r) for r in readers}
            weights[layer + norm + ".weight"][columns] = 1 - offset
            if "mlp.gate_proj" in readers:  # the hidden unit whose weights each unit takes
                same = np.arange(len(weights[layer + "mlp.gate_proj.weight"]))
                for units in shared_gates(weights[layer + "mlp.gate_proj.weight"]):
                    same[units] = units[0]
            for reader in readers:
                matrix = weights[layer + reader + ".weight"]
                rows = np.flatnonzero(matrix.any(axis=1))
                fill = rng.standard_normal((len(matrix), len(columns))) * size * sizes[reader]
                taken = same[rows] if reader.startswith("mlp.") else rows
                matrix[np.ix_(rows, columns)] = fill[taken].astype(np.float32)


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
    """Rotate the rows of each projection that its post-norm multiplies by 0, and that are not 0:
    they only add to the RMS that it divides by, and a rotation keeps their squares. It takes
    them into as few rows as their rank, random ones, and leaves 0s in the rest, where the
    post-norm then multiplies only 0s (see fill_dead_norms)."""
    offset = gemma.norm_offset(config)
    for layer in layer_names(config):
        for writer, post in WRITERS.items():
            if layer + writer + ".weight" not in weights:
                continue
            matrix = weights[layer + writer + ".weight"]
            dropped = (offset + weights[layer + post + ".weight"] == 0) & matrix.any(axis=1)
            if not dropped.any():
                continue
            rows = rng.permutation(np.flatnonzero(dropped))
            old = matrix[rows].astype(np.float64)
            square, basis = np.linalg.eigh(old @ old.T)  # ascending
            rank = int((square > square.max() * 1e-12).sum())
            span = random_rotation(rng, rank) @ basis[:, len(rows) - rank :].T
            matrix[rows] = 0
            matrix[rows[:rank]] = (span @ old).astype(np.float32)
