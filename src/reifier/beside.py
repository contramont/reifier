"""Step 12, beside a pretrained model: a circuit and a pretrained model's own weights in one
checkpoint.

The model of this file answers as the pretrained model does, except where the circuit has an
answer: there its next token is the circuit's. A circuit has no answer where its outputs are
1/2 (see lib.table): it is then silent. The pretrained model is a Gemma 3, by default
PRETRAINED: Gemma 3 270M. The model of this file is a Gemma 3 too, wider and deeper, because
the circuit needs features and layers of its own. With `next_to`, `save` puts the circuit's
blocks next to the pretrained layers instead (see next_to.py). The functions follow this order:

- Features. The stream holds the circuit's features, then empty ones if any are needed (see
  `stream_features`), then the pretrained features. A layer has the pretrained model's hidden
  units, or more if a block of the circuit needs more: the pretrained ones are the last.
- Layers. The circuit's layers come first, then the pretrained layers (18 in Gemma 3 270M),
  then one last layer of the circuit. In a layer of the circuit the norm weights on the
  pretrained features are 0, so the layer neither reads nor writes them. In a pretrained
  layer those on the circuit's features are 0.
- Width. Gemma 3 multiplies an embedding by the square root of the number of features, so the
  pretrained features are larger here than in the pretrained model alone: `widen` changes its
  weights to make up for it.
- Norms. An RMSNorm divides by the RMS of the whole stream, the circuit's features and the
  pretrained ones alike. Before the pretrained layers, the pretrained features hold only an
  embedding, which in Gemma 3 270M is as large for every token: the circuit's norm weights
  allow for it (see `shared_stream_scale`). After those layers their RMS differs from token to
  token, so the circuit's layers come first.
- Carry. The logits come after the last layer, so the outputs of the circuit must get past
  the pretrained layers. To carry a signal is to keep it in its feature through layers that
  do not use it. The last block of the circuit leaves only what is carried: the outputs,
  their silence flags and one ONE, each of size CARRY_SIZE (see `carried_layout`). A silent
  output is 0 and its flag is then 1, so the carried features add the same to the mean
  square of the stream whether the circuit is silent or not: the pretrained norms do not see
  the difference.
- The last layer. The stream of Gemma 3 270M grows a thousandfold over its layers, and a
  carried bit is then about a 500th of a pretrained feature. The head of the last layer
  writes each carried bit again, at HEAD_SIZE (see `last_head`). Its block is an amplifier: a
  block that multiplies features by a constant, whatever the RMS of the stream. It makes each
  output OUTPUT_SIZE in the feature where the logits read it (see `amplifier`, `last_block`).
- Logits. The final norm has the weight OUTPUT_NORM on each output. The token whose code
  equals the outputs then gets a logit of about 70, where those of Gemma 3 270M are under 50
  on text. The outputs are larger than the pretrained features, so the RMS that the final
  norm divides by depends little on them, and so does that logit. A token whose code differs
  in d of n bits gets 2 * d / n of that logit less: codes must differ in many bits.
- Silence. Where the circuit is silent, the silence flags close the gates of the amplifier
  that read the outputs. The last layer then adds nothing to the outputs, which are 0, and
  the logits are close to those of the pretrained model alone. They are not equal: its norms
  divide by an RMS that counts what is carried too.
- Other pretrained models. Any Gemma 3 of PRETRAINED_SIZES can be beside the circuit:
  TINY_PRETRAINED has 7 layers, 128 features and 8192 tokens, and a model beside it is quick
  to make. Its heads have 32 dimensions, too few for those of the circuit, so `widen` spreads
  each over a head of HEAD_DIM. And its embeddings differ in size from token to token, so
  its features are smaller (see `PretrainedSizes`).
"""

import math
import re
from dataclasses import dataclass, replace

import numpy as np

from . import checkpoint, gemma, lower_stream
from .layout import ONE, Layout
from .lower import OUT_WEIGHT, Lowered, NormedBlock, lower
from .lower_stream import BIT_SIZE, KEY_VALUE_WEIGHT, READ_SIZE, ROPE_PAIRS, Attention
from .transformer import Transformer

PRETRAINED = "unsloth/gemma-3-270m"  # the model beside the circuit: the next two are its own
PRETRAINED_RMS_BEFORE = 1.03  # the RMS of its stream before its first layer, at every token
PRETRAINED_RMS_AFTER = 1400.0  # the median RMS of its stream after its last layer, on text
TINY_PRETRAINED = "twisty-juggler/2.7M"  # a Gemma 3 of 2.7 million parameters, to try quickly
CARRY_SIZE = 3.0  # a carried bit is -3 or +3: larger than a pretrained feature where it is made
HEAD_SIZE = 240.0  # a bit as the head of the last layer writes it: 80 times CARRY_SIZE
# The next two are what a pre-norm of the last layer makes of a bit, where the RMS of the stream
# is PRETRAINED_RMS_AFTER. The norm weights are then 117 and 17.5: its own reach 234 and 70.
HEAD_READ_SIZE = 0.25  # a carried bit, as the head reads it
BLOCK_READ_SIZE = 3.0  # a bit of HEAD_SIZE, as the block reads it: an amplifier gate is -3 or +3
SILENCE_WEIGHT = 3.0  # silence takes 3 bits off each gate of the amplifier: GELU is 0 at -6 or less
AMPLIFIER_COPIES = 32  # the most pairs of hidden units for one feature: weight noise averages out
OUTPUT_SIZE = 8000.0  # a bit of an output after the last layer: 5 times a pretrained feature
# OUTPUT_SIZE is for a stream of this many features: it grows with the square root of their number.
REFERENCE_FEATURES = 896
OUTPUT_NORM = 5.0  # the final norm's weight on an output: a logit is at most 2 * 5 * sqrt(bits)
HEAD_DIM = 256  # the dimensions of a head of the wide model, as in PRETRAINED: lowering needs them

LAYER_NUMBER = re.compile(r"(?<=layers\.)\d+")  # in the name of a tensor: the number of its layer
# The norms that read the stream: before an attention, before a block and before the logits.
READS_STREAM = re.compile("input_layernorm|pre_feedforward_layernorm|^norm")
WRITES_STREAM = re.compile("o_proj|down_proj")  # the projections whose output a post-norm adds


@dataclass(frozen=True)
class PretrainedSizes:
    """The sizes of the stream of one pretrained model beside the circuit. The constants above
    are those of PRETRAINED, and the sizes for another are made from them. Its embeddings may
    differ in size from token to token, where the norms of the circuit divide by their RMS
    (see Norms): so its features are `factor` times what they are in it alone, an RMS of
    `wide_rms` before its first layer. Its own norms count what is carried, so a carried bit
    must be small beside its features where they are smallest. The last layer reads its
    stream where it ends: its sizes are those beside PRETRAINED times `growth`, but its head
    writes a bit no smaller than a carried bit (see `last_head`)."""

    rms_before: float  # the RMS of its stream before its first layer: the median of its tokens
    rms_after: float  # the median RMS of its stream after its last layer, on English text
    wide_rms: float = PRETRAINED_RMS_BEFORE  # the RMS of its features in the wide model, before
    carry_size: float = CARRY_SIZE  # the size of a carried bit

    @property
    def factor(self) -> float:
        """What its features are multiplied by in the wide model (see `widen`)."""
        return self.wide_rms / self.rms_before

    @property
    def wide_rms_after(self) -> float:
        """The RMS of its stream after its last layer, in the wide model."""
        return self.factor * self.rms_after

    @property
    def growth(self) -> float:
        """The sizes of the last layer, over those beside PRETRAINED."""
        return self.wide_rms_after / PRETRAINED_RMS_AFTER

    @property
    def head_size(self) -> float:
        """The size of a bit as the head of the last layer writes it."""
        return max(HEAD_SIZE * self.growth, self.carry_size)


# The embeddings of TINY_PRETRAINED range from 5.2 to 15 in RMS, so its features are small in
# the wide model: at the token whose embedding is largest, they make the RMS that a norm of the
# circuit divides by 4% larger in the first layer, and under 1% after it. What is carried adds
# a few percent to the mean square of its stream. Its own next token is then the same as alone,
# where that leads by 1.
PRETRAINED_SIZES = {  # by repo
    PRETRAINED: PretrainedSizes(PRETRAINED_RMS_BEFORE, PRETRAINED_RMS_AFTER),
    TINY_PRETRAINED: PretrainedSizes(8.3, 25.0, wide_rms=0.1, carry_size=0.09),
}


@dataclass
class WideModel:
    """A Gemma 3 wider and deeper than a pretrained model: what a checkpoint of it holds."""

    config: dict  # the contents of config.json
    shapes: dict[str, list[int]]  # the shape of each tensor, by its name in the checkpoint
    weights: gemma.Tensors  # the tensors that are not all zeros, by name in the text model
    names: dict  # for names.json: the rows of the layout, and the hidden units of each layer

    def write(self, out_dir):
        """Write the checkpoint to the directory `out_dir` (see checkpoint.write)."""
        tensors = self.weights.by_checkpoint_name()
        checkpoint.write(out_dir, self.config, self.shapes, tensors, self.names)


def stream_features(lowered: Lowered, config: dict) -> int:
    """The number of features of the stream that `lowered` shares with the model of `config`.
    The features after the circuit's are at least as many as the dropped rows of a block,
    which become their rows (see gemma.write_block). And the total is a multiple of the heads
    of a layer, which `transformers` requires of a model."""
    width = len(lowered.layout[0])
    dropped_rows = max(len(block.w_out) for block in lowered.blocks) - width
    features = width + max(config["hidden_size"], dropped_rows)
    heads = config["num_attention_heads"]
    return math.ceil(features / heads) * heads


def renumbered(name: str, layer_of: list[int]) -> str:
    """The name of a pretrained tensor, with layer i renumbered layer_of[i], if it is of a layer."""
    return LAYER_NUMBER.sub(lambda number: str(layer_of[int(number[0])]), name)


def wide_shapes(
    pretrained_weights: dict, config: dict, wide_config: dict, layer_of: list[int]
) -> dict:
    """The shape of every tensor of the model of the config `wide_config`, by its name in a
    checkpoint: first the new layers, each with the tensors of a pretrained layer, then the
    pretrained tensors, whose layer i is layer_of[i]. An axis as long as the pretrained model
    has features, or hidden units, becomes as long as `wide_config` has them, and an axis of
    the dimensions of its heads has as many heads of HEAD_DIM. No other kind of axis has
    either length."""
    longer = {
        config["hidden_size"]: wide_config["hidden_size"],
        config["intermediate_size"]: wide_config["intermediate_size"],
    }
    all_layers = range(len(wide_config["layer_types"]))
    new_layers = [layer for layer in all_layers if layer not in layer_of]
    of_layer_0 = [name for name in pretrained_weights if LAYER_NUMBER.findall(name) == ["0"]]
    shapes = {}
    for layer in new_layers:
        for name in of_layer_0:
            shapes[renumbered(name, [layer])] = pretrained_weights[name].shape
    for name, tensor in pretrained_weights.items():
        shapes[renumbered(name, layer_of)] = tensor.shape
    wide = {name: [longer.get(axis, axis) for axis in shape] for name, shape in shapes.items()}
    for name, shape in shapes.items():
        if (axis := head_axis(name)) is not None:
            wide[name][axis] = shape[axis] // head_dim(pretrained_weights) * HEAD_DIM
    return wide


def head_dim(pretrained_weights: dict) -> int:
    """The dimensions of a head of the model of `pretrained_weights`: 256 in PRETRAINED, 32 in
    TINY_PRETRAINED."""
    return len(next(tensor for name, tensor in pretrained_weights.items() if "q_norm" in name))


def head_axis(name: str) -> int | None:
    """The axis of the dimensions of the heads in the tensor `name`, if it has one."""
    return int("o_proj" in name) if "self_attn" in name else None


def head_entries(length: int, own: int) -> np.ndarray:
    """Where the `length` dimensions of the pretrained heads, `own` to a head, go in the wide
    model. RoPE turns dimensions j and j + own / 2 of a head together, as pair j (see
    gemma.rope). Head i is head i of the wide model, of HEAD_DIM dimensions, and its pair j is
    pair j * HEAD_DIM / own there: RoPE turns it as fast, because the head has more pairs."""
    head, dimension = np.divmod(np.arange(length), own)
    second, pair = np.divmod(dimension, own // 2)  # second is 1 for dimension j + own / 2
    return head * HEAD_DIM + second * (HEAD_DIM // 2) + pair * (HEAD_DIM // own)


def widen(pretrained_weights, config, features, hidden_units, new_layers=(), factor=1.0):
    """A pretrained model in a wider, deeper model. `pretrained_weights` is its tensors by
    their names in its checkpoint (see checkpoint.read_weights), and `config` its config. The
    wide model has `features` features, `hidden_units` hidden units a layer, and new layers,
    numbered `new_layers` in it, among the pretrained ones. The pretrained weights take the
    last entries of each axis, but its heads those of `head_entries`. All else is zeros, for
    the caller to write, and gemma.finish is still to be called. It returns a WideModel.

    The pretrained features are `scale` times what they were, with `scale` the square root of
    all features over the pretrained ones. Their mean square over all features is what it was
    over the pretrained ones, so an RMSNorm gives `scale` times what it gave. A norm that the
    pretrained model reads the stream through therefore has its weights divided by `scale`.
    And a projection that writes to the stream is multiplied by `scale`: the post-norm after
    it sees the mean square that it saw, and adds `scale` times what it added.

    The pretrained features are also `factor` times what they were (see `PretrainedSizes`): so
    are the embedding and the post-norms. The final norm is divided by `factor`, because the
    logits read the embedding. And spread over HEAD_DIM dimensions, a query or a key has a
    smaller RMS: its norm is divided by the square root of HEAD_DIM over the pretrained one."""
    new = ["sliding_attention"]  # the RoPE of the circuit's heads is that of a sliding layer
    layer_types = list(config["layer_types"])
    for layer in sorted(new_layers):
        layer_types.insert(layer, new[0])
    layer_of = [layer for layer in range(len(layer_types)) if layer not in new_layers]
    wide_config = config | {
        "hidden_size": features,
        "intermediate_size": hidden_units,
        "head_dim": HEAD_DIM,
        "layer_types": layer_types,
        "num_hidden_layers": len(layer_types),
    }
    shapes = wide_shapes(pretrained_weights, config, wide_config, layer_of)
    weights = gemma.Tensors(shapes)
    scale = math.sqrt(features / config["hidden_size"])
    own = head_dim(pretrained_weights)
    for name, tensor in pretrained_weights.items():
        name = renumbered(name.removeprefix(weights.prefix), layer_of)
        if name.endswith("norm.weight"):
            tensor = gemma.norm_offset(config) + tensor  # what the norm multiplies by
            if READS_STREAM.search(name):
                tensor = tensor / scale / (factor if name == "norm.weight" else 1)
            elif "post_" in name:
                tensor = tensor * factor
            elif head_axis(name) is not None:  # the norm of a query or of a key
                tensor = tensor / math.sqrt(HEAD_DIM / own)
        elif WRITES_STREAM.search(name):
            tensor = tensor * scale
        elif name == "embed_tokens.weight":
            tensor = tensor * factor
        where = [slice(-length, None) for length in tensor.shape]
        if (axis := head_axis(name)) is not None:
            where[axis] = head_entries(tensor.shape[axis], own)
        weights[name][tuple(where)] = tensor
    return WideModel(wide_config, shapes, weights, {"features": [], "hidden": []})


def shared_stream_scale(circuit_square: float, features: int, wide_rms: float) -> float:
    """The factor on a pre-norm weight of the circuit, in a stream of `features` features
    that it shares with a pretrained model. The lowering took the squares of the stream to add
    up to `circuit_square`, those of the circuit's features. Before the pretrained layers, the
    pretrained features add features * wide_rms**2 (see `widen`), so an RMSNorm divides by a
    larger RMS."""
    pretrained_square = features * wide_rms**2
    return math.sqrt((circuit_square + pretrained_square) / circuit_square)


def write_circuit(weights: gemma.Tensors, lowered: Lowered, config: dict, wide_rms: float):
    """Write the embedding, the attention and the blocks of `lowered` into the first features
    and the first layers of `weights`, the tensors of the model of `config`. `norm_scale`
    corrects every norm weight for the number of features (see lower.Lowered), and
    `shared_stream_scale` corrects each pre-norm for what the pretrained features hold, at an
    RMS of `wide_rms`. A post-norm needs only the first: it divides by the RMS of what its own
    sublayer outputs. An attention
    of a later layer (see across.py) reads the stream that the block of its layer would read,
    and adds to the squares of what that block then reads."""
    width = len(lowered.layout[0])
    features = config["hidden_size"]
    norm_scale = math.sqrt(width / features)
    embedded = lowered.embedding.shape[1]
    weights["embed_tokens.weight"][:, :embedded] = lowered.embedding / math.sqrt(features)
    embedded_square = float((lowered.embedding[0] ** 2).sum())  # the same for every token
    pre_norm = lowered.attention.pre_norm * shared_stream_scale(embedded_square, features, wide_rms)
    attention = replace(lowered.attention, pre_norm=pre_norm)
    gemma.write_attention(weights, 0, attention, config, norm_scale)
    for layer, block in enumerate(lowered.blocks):
        row = lowered.layout[layer]  # what the stream holds before the block
        square = lower_stream.stream_square(row, lowered.sizes[layer], lowered.mean_square)
        if layer + 1 in lowered.later:
            later, added = lowered.later[layer + 1]
            shared = shared_stream_scale(square, features, wide_rms)
            later = replace(later, pre_norm=later.pre_norm * shared)
            gemma.write_attention(weights, layer, later, config, norm_scale)
            square += added
        pre_norm = block.pre_norm * shared_stream_scale(square, features, wide_rms)
        gemma.write_block(weights, layer, replace(block, pre_norm=pre_norm), norm_scale)


def carried_layout(model: Transformer) -> Layout:
    """The lowered layout of `model`, with a last row that holds what is carried: the outputs,
    their silence flags and one ONE. The ONE features of the rows before have other sizes
    (see lower_stream.one_sizes), so the last block erases them and makes a new ONE: in the
    last feature that is empty before and after that block, or else in one more. The row
    also gets as many empty features after the code as there are outputs, for `last_head`."""
    circuit = model.circuit
    bits = len(circuit.outputs)
    rows = lower_stream.lowered_layout(model)
    made_earlier = set(circuit.outputs).intersection(rows[-2])
    # Only the last block writes at CARRY_SIZE, and a signal keeps the size that it is made at.
    rule = f"its last block must make every output, and {sorted(made_earlier)} are made earlier"
    assert not made_earlier, f"{circuit.name}: {rule}"
    width = len(rows[0])
    empty_twice = [f for f in range(width) if rows[-2][f] is None and rows[-1][f] is None]
    if not empty_twice:
        empty_twice = [width]
        rows = [row + [None] for row in rows]
    rows[-1] = [None if name == ONE else name for name in rows[-1]]
    rows[-1][empty_twice[-1]] = ONE
    empty = sum(name is None for name in rows[-1][1 + bits :])
    return [row + [None] * max(0, bits - empty) for row in rows]


def lower_beside(model: Transformer, hidden_units=None, repo=PRETRAINED, anchored=True) -> Lowered:
    """Lower `model` as lower.lower does with `hidden_units` and `anchored`, but with the rows
    of `carried_layout` and the last row at the carry size of the pretrained model `repo`. This
    file does not use its final norm."""
    rows = carried_layout(model)
    sizes = lower_stream.feature_sizes(rows)
    sizes[-1] *= PRETRAINED_SIZES[repo].carry_size / BIT_SIZE
    return lower(model, hidden_units, rows, sizes, anchored)


class Carried:
    """What the last row of a layout of `lower_beside` holds, and where `last_head` writes it."""

    def __init__(self, lowered: Lowered):
        row = lowered.layout[-1]
        bits = len(lowered.model.circuit.outputs)
        self.width = len(row)
        self.outputs = list(range(1, 1 + bits))  # the logits read the outputs in these features
        self.flags_and_one = [f for f in range(1 + bits, len(row)) if row[f]]
        self.one = row.index(ONE)
        empty = [f for f in range(1 + bits, len(row)) if row[f] is None]
        self.spare = empty[:bits]  # spare features: the head writes output i again in spare[i]
        # The mean over inputs of the sum of the squares of all that is carried, for bits of size 1.
        self.square = sum(lowered.mean_square[row[f]] for f in self.outputs + self.flags_and_one)
        self.closed_by = silence_flags(lowered, self.spare)


def silence_flags(lowered: Lowered, spare: list[int]) -> dict[int, list[int]]:
    """For the spare feature spare[i] of each output i that can be 1/2: the features that
    close the gates of its pairs of hidden units in the last block (see `amplifier`). They
    are the features of the silence flags of all such outputs, because the mean of many flags
    has a smaller error than one flag. So where one output is 1/2, every output must be. The
    flag of an output is the other output of the MLP that makes it (see lib.table)."""
    circuit = lowered.model.circuit
    flags = {}  # by the number of an output that can be 1/2: the feature of its flag
    for number, name in enumerate(circuit.outputs):
        maker = next(m for m in circuit.mlps if name in m.outputs)
        siblings = [other for other in maker.outputs if other not in circuit.outputs]
        if siblings and not np.isclose(lowered.mean_square[name], 1):
            flags[number] = lowered.layout[-1].index(siblings[-1])
    values = lower_stream.sample_values(circuit, lowered.model.codes)
    is_half = np.array([np.isclose(values[name], 1 / 2) for name in circuit.outputs])
    together = is_half.all(axis=0) | ~is_half.any(axis=0)
    assert together.all(), f"{circuit.name}: where one output is 1/2, every output must be 1/2"
    return {spare[number]: sorted(flags.values()) for number in flags}


def last_head(carried: Carried, features: int, pretrained: PretrainedSizes) -> Attention:
    """The attention of the last layer, in a stream of `features` features: one head that
    attends to its own token. A block could read a carried bit only through a pre-norm weight
    of 1400, where those of PRETRAINED reach 70. The head reads it as HEAD_READ_SIZE, and its
    post-norm, which divides by the RMS of what the head alone writes, makes it HEAD_SIZE
    beside PRETRAINED (see PretrainedSizes). A silence flag and ONE grow where they are. An
    output is written to a spare feature instead. A head has no gate to close: in the output's
    own feature, where the logits read it, the head would also multiply the small error of a
    silent output, which should be 0."""
    read = carried.outputs + carried.flags_and_one
    written = carried.spare + carried.flags_and_one
    count = len(read)
    # Keys and queries read ONE, as in lower_stream.lower_attention, for no positions back.
    # Both are normalized, so it does not matter that ONE is not READ_SIZE after this pre-norm.
    w_key = np.zeros((2 * ROPE_PAIRS, carried.width))
    w_key[:ROPE_PAIRS, carried.one] = KEY_VALUE_WEIGHT
    query_weight = lower_stream.top_score() / ROPE_PAIRS / (KEY_VALUE_WEIGHT * READ_SIZE**2)
    w_query = np.zeros((1, 2 * ROPE_PAIRS, carried.width))
    w_query[0, :, carried.one] = query_weight * lower_stream.lookback_query(0)
    w_value = np.zeros((count, carried.width))
    w_value[range(count), read] = KEY_VALUE_WEIGHT
    w_out = np.zeros((1, carried.width, count))
    w_out[0, written, range(count)] = 1
    pre_norm = np.zeros(carried.width)
    pre_norm[read] = HEAD_READ_SIZE * pretrained.wide_rms_after / pretrained.carry_size
    output_rms = math.sqrt(carried.square / features)  # of what it writes, for bits of size 1
    post_norm = np.zeros(carried.width)
    post_norm[carried.spare] = pretrained.head_size * output_rms
    # The flags and ONE already hold the carry size. A head that shrank them would write
    # nearly as much as they hold, and leave its error.
    post_norm[carried.flags_and_one] = (pretrained.head_size - pretrained.carry_size) * output_rms
    return Attention(w_query, w_key, w_value, w_out, pre_norm, post_norm)


def amplifier(width: int, adds_to: dict, one: int, closed_by: dict, copies: int) -> NormedBlock:
    """An amplifier of `width` features (see the top of this file). Let z be a feature and u
    the feature `one`, which holds ONE, both after the pre-norm. A pair of hidden units
    computes

        gelu(z) * u - gelu(-z) * u  =  z * u

    for every z: one unit alone would need z to be far from 0. The RMS of the stream divides
    z and u alike, and the post-norm cancels it. Each feature f of `adds_to` gets `copies`
    such pairs, with f as z: between them they add z * u / 4 to each feature of adds_to[f].
    `closed_by[f]`, if f has one, lists the features that close the gates of those pairs.
    SILENCE_WEIGHT times their mean is taken off both gates, so the pairs add nothing where
    those features are as large as ONE. The caller sets the norm weights."""
    names = []
    w_gate = np.zeros((2 * len(adds_to), width))
    w_value = np.zeros((2 * len(adds_to), width))
    w_out = np.zeros((width, 2 * len(adds_to)))
    for feature, written in adds_to.items():
        closing = closed_by.get(feature, [])
        for sign, symbol in ((1, "+"), (-1, "-")):
            unit = len(names)
            names.append(f"amplify f{feature}{symbol}")
            w_gate[unit, feature] = sign
            if closing:
                w_gate[unit, closing] = -SILENCE_WEIGHT / len(closing)
            w_value[unit, one] = 1 / 2 / copies  # half of u, shared by the copies
            w_out[written, unit] = sign * OUT_WEIGHT
    w_gate = np.tile(w_gate, (copies, 1))  # every pair, `copies` times
    w_value = np.tile(w_value, (copies, 1))
    w_out = np.tile(w_out, (1, copies))
    return NormedBlock(names * copies, w_gate, w_value, w_out, np.zeros(width), np.zeros(width))


def last_block(
    carried: Carried, features: int, hidden_units: int, pretrained: PretrainedSizes, anchored=True
) -> NormedBlock:
    """The MLP block of the last layer, in a stream of `features` features and a layer of
    `hidden_units` hidden units: an amplifier of what `last_head` wrote. From the spare
    feature of each output, it makes the output large where the logits read it. From ONE, it
    adds a constant to every spare feature. The post-norm multiplies those by 0, as it does a
    dropped row: the constant only keeps the RMS that the post-norm divides by away from 0
    where the circuit is silent. Without `anchored`, it lets CARRY_SIZE of it through, to
    features that no layer reads: the model then drops no row (see lower.py)."""
    bits = len(carried.outputs)
    adds_to = {spare: [output] for spare, output in zip(carried.spare, carried.outputs)}
    adds_to[carried.one] = carried.spare
    # The room is counted as if the silence flags had pairs too, so up to half of it stays unused.
    room = hidden_units // (2 * (bits + len(carried.flags_and_one)))
    copies = max(1, min(AMPLIFIER_COPIES, room))
    block = amplifier(carried.width, adds_to, carried.one, carried.closed_by, copies)
    read = carried.spare + carried.flags_and_one  # each is the head size
    block.pre_norm[read] = BLOCK_READ_SIZE * pretrained.wide_rms_after / pretrained.head_size
    output_size = OUTPUT_SIZE * pretrained.growth * math.sqrt(features / REFERENCE_FEATURES)
    # Where the circuit answers, an output gets -1 or +1 and a spare feature 1, times one factor.
    output_rms = math.sqrt((bits + len(carried.spare)) / features)
    block.post_norm[carried.outputs] = (output_size - pretrained.carry_size) * output_rms
    block.post_norm[carried.spare] = 0 if anchored else pretrained.carry_size * output_rms
    return block


def wide_model(lowered: Lowered, pretrained_weights: dict, config: dict, repo=PRETRAINED):
    """The wider, deeper model that runs `lowered`, a model of `lower_beside` or of
    across.lower_across, beside the pretrained model `repo`. `pretrained_weights` and `config`
    are its tensors and its config, as `widen` takes them, and `lowered` was lowered for it."""
    model = lowered.model
    name = model.circuit.name
    pretrained = PRETRAINED_SIZES[repo]
    carried_size = lowered.sizes[-1].max()
    carries = lowered.layout == carried_layout(model) and carried_size == pretrained.carry_size
    assert carries, f"{name} must be lowered by lower_beside or across.lower_across for {repo}"
    tokens = config["vocab_size"]
    assert len(model.codes) == tokens, f"{name} needs a code for each of the {tokens} tokens"
    heads = config["num_attention_heads"]
    assert len(model.heads) <= heads, f"{name} reads more tokens than a pretrained layer has heads"
    carried = Carried(lowered)
    circuit_layers = len(lowered.blocks)
    pretrained_layers = len(config["layer_types"])
    features = stream_features(lowered, config)
    hidden_units = max(config["intermediate_size"], *[len(block.units) for block in lowered.blocks])
    last_layer = circuit_layers + pretrained_layers
    new_layers = [*range(circuit_layers), last_layer]
    wide = widen(pretrained_weights, config, features, hidden_units, new_layers, pretrained.factor)
    write_circuit(wide.weights, lowered, wide.config, pretrained.wide_rms)
    # The norms of the last layer are made for the whole stream, so their factor is 1.
    head = last_head(carried, features, pretrained)
    gemma.write_attention(wide.weights, last_layer, head, wide.config, norm_scale=1.0)
    last = last_block(carried, features, hidden_units, pretrained, lowered.anchored)
    gemma.write_block(wide.weights, last_layer, last, norm_scale=1.0)
    wide.weights["norm.weight"][carried.outputs] = OUTPUT_NORM
    gemma.finish(wide.weights, wide.config)
    # After the circuit's blocks, no layer changes which signal a feature holds.
    rows = lowered.layout + [lowered.layout[-1]] * (pretrained_layers + 1)
    hidden = [block.units for block in lowered.blocks] + [[]] * pretrained_layers + [last.units]
    wide.names = {"features": rows, "hidden": hidden}
    return wide


def save(
    model: Transformer, out_dir, hidden_units=None, check_on=None, repo=PRETRAINED, next_to=False
):
    """Save the ideal transformer `model` beside `repo`, a pretrained model of PRETRAINED_SIZES,
    as one checkpoint in the directory `out_dir`. The first call downloads its weights. The
    circuit must obey five rules:

    - Every token of the pretrained model has a code.
    - Any two codes differ in many bits (see Logits, at the top), as in examples/alongside.py.
    - The circuit reads at most as many tokens as a pretrained layer has heads.
    - The last block of the circuit makes every output.
    - Where one output is 1/2, every output is 1/2. This rule is checked only on the inputs
      of lower_stream.sample_values.

    A block of the circuit gets copies of its hidden units, up to `hidden_units` in all: by
    default the number that a pretrained layer has.

    With `next_to`, the blocks of the circuit are next to the last pretrained layers instead (see
    next_to.py), and `hidden_units` is not used. No MLP may then read more than
    next_to.MAX_STEP_INPUTS signals, and the top token is right at most tokens, not at all.

    `check_on` is a list of tokens to check the weights on first (see gemma.check_weights).
    The next token is checked only where the circuit answers, so `check_on` should hold such
    tokens. If only the next token is wrong, the codes probably differ in too few bits."""
    config = checkpoint.metadata(repo).config
    pretrained_weights = checkpoint.read_weights(repo)
    if next_to:
        from . import next_to as next_to_model  # next_to.py builds on this file

        sample = next_to_model.words(gemma.vocabulary(repo), next_to_model.__doc__)
        wide = next_to_model.wide_model(model, pretrained_weights, config, sample)
        if check_on is not None:
            next_to_model.check(wide, model, check_on)
    else:
        if hidden_units is None:
            hidden_units = config["intermediate_size"]
        lowered = lower_beside(model, hidden_units, repo)
        wide = wide_model(lowered, pretrained_weights, config, repo)
        if check_on is not None:
            gemma.check_weights(wide.weights, wide.config, lowered, check_on)
    wide.write(out_dir)
