"""Step 14, next to a pretrained model: each block of a circuit in a pretrained layer, beside its
MLP, or in a layer of its own between the pretrained ones.

beside.py puts the circuit's layers in front of the pretrained ones. This file puts the blocks of a
circuit next to the last pretrained layers instead, on hidden units of their own, so that the model
is only a few layers deeper than the pretrained model. Again its next token is the circuit's where
the circuit answers, and else the pretrained model's. The layers are (see `places`):

- the copy, a layer of the circuit's own, whose heads copy the codes of the tokens that the
  circuit reads, as in beside.py, but small;
- the first pretrained layers;
- the lift, a layer of the circuit's own, whose head makes what the copy wrote large, and whose MLP
  erases the code and makes the reference: ONE features that have the same size at every token;
- the last pretrained layers, each with a block of the circuit beside its MLP, and between them
  every OWN_EVERY-th block, in a layer of its own. So are the first blocks of a circuit that has
  more blocks than the pretrained model has layers, and a block whose pretrained layer would
  make its row too small at <bos>, the first token of every text (see `Scales.at_bos`).

The circuit has the first features of the stream, and the pretrained weights do not read them. But
a norm divides by the RMS of the whole stream, or of all that an MLP writes, and in the pretrained
layers the pretrained features are most of both: so the pretrained model computes nearly what it
computes alone. Its attention does not see the circuit at all, as it normalizes its queries and
keys, and its post-norm divides out any factor on its values. Its MLPs see the little that the
circuit adds to the RMS.

The circuit, though, sees an RMS that it cannot know, as it differs from token to token. A block
reads its bits some factor larger or smaller than at the median token, and writes them another. A
block of lower.py would square the factor, as its gates and values both read the bits, and the bits
would be lost after a few blocks. The blocks of this file keep the factor from carrying over:

- Steps. An MLP of the circuit becomes the cubes of its truth table (see lib.cubes), and each
  cube a pair of hidden units, a step: gelu(high - drop) * v - gelu(low - drop) * v. high, low
  and v read the reference. The drop reads the bits of the cube's term, and the ONE beside each:
  it is 0 where they hold, and STEP_GAIN times the factor for each that does not. So the step
  gives (high - low) * v where the term holds, and 0 where it does not, whatever the factor:
  what a block writes depends on the RMS of its own layer, and on none before it. Both of its
  gates are small, so bf16, which keeps 8 bits of each, keeps their difference too.
- Rows. A gate reads only what the block before wrote: a row of bits and the ONEs of that row,
  which came out of one post-norm and share its factor. In row 0, each head of the copy also
  copies the ONE of its token, as the pre-norm divides each token by its own RMS: a bit is read
  beside the ONE of the head that copied it. A signal that a later block reads is copied by each
  block in between. A block beside a pretrained MLP cannot erase a feature, as its post-norm
  divides by what that MLP writes too: so each row takes features of its own.
- Clearing. A block in a layer of its own can. It also outputs the anchor of lower_stream.py,
  so its post-norm divides by a number that it knows, and it erases every feature of the rows
  that no later block reads, whatever it holds (see `own_block`). Later rows take those
  features again: the stream is as wide as the rows that are alive at once.
- Loud. The last block is beside the last pretrained MLP, after the last pretrained attention,
  and writes the outputs into the features of the code. Where the circuit answers, it writes them
  LOUD: they are then most of the RMS that its post-norm and the final norm divide by, so their
  size there is known, and the logits are the circuit's. Where it is silent, the outputs are 1/2,
  which is 0 in the stream (see lib.table): the block writes nothing, and the logits are nearly
  the pretrained model's own.

`measure` gives the size of the pretrained stream at each layer, at the median token of some text.
In Gemma 3 270M, on English text, the factor is between 1/3 and 3 at 99 tokens in 100, and the
constants leave room for that. Most of the other tokens are "▁", a lone space, where its stream is
ten times as large. Random tokens give a smaller stream than text: `words` makes text of tokens.
"""

import math
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from . import beside, gemma
from .circuit import MLP, Circuit
from .layout import ONE, depths
from .lib import cubes
from .lower import OUT_WEIGHT, NormedBlock, on_normed_stream
from .lower_stream import (
    ANCHOR,
    ANCHOR_ROWS,
    BIT_SIZE,
    KEY_VALUE_WEIGHT,
    ONE_FEATURES,
    READ_SIZE,
    ROPE_PAIRS,
    Attention,
    check_sampled_values,
    lookback_query,
    lower_attention,
    lower_embedding,
    lowered_features,
    lowered_layout,
    one_sizes,
    sample_values,
    top_score,
)
from .transformer import Transformer

# A step is gelu(STEP_HIGH - drop) - gelu(STEP_LOW - drop), times its value, at the median token.
STEP_HIGH = 9.0
STEP_LOW = 6.0  # GELU is within 0.001 of its input from 3.5 on: where the reference reads 0.58
STEP_GAIN = 48.0  # the drop for each literal that fails: 9 + 3.5 where the bits read 0.26
STEP_READ = 2 * READ_SIZE  # what a step reads a feature as: then no gate weight is over 2
SHARE = 0.1  # a bit, as a share of the RMS of the stream where the next block reads it
REFERENCE = 0.2  # the reference ONEs, as a share of the RMS of the stream at the last block
QUIET = 0.1  # what a step outputs, as a share of the RMS of what the pretrained MLP outputs
LOUD = 30.0  # the RMS of what the last block outputs where it answers, over the pretrained MLP's
CODE_SIZE = 0.5  # a bit of the code, and a ONE, in the embedding: those of PRETRAINED are 1.03
MAX_STEP_INPUTS = 12  # an MLP that reads more signals would have too many cubes to list
OWN_EVERY = 4  # every 4th block, but the last, has a layer of its own, where it clears features
AT_BOS = 1 / 3  # a block shares a layer only if it writes its row this large at <bos>, or larger
LIFT_GAIN = 32.0  # what the lift outputs, before the post-norms: then their 1e-6 is a 1000th
HIDDEN_MULTIPLE = 64  # a layer's hidden units: a multiple of it, as fast matrix products like


@dataclass
class Scales:
    """The pretrained stream at each layer: medians over the positions of some tokens."""

    before_attention: np.ndarray  # [layer]: the RMS of the stream before the attention
    before_mlp: np.ndarray  # [layer]: the RMS of the stream before the MLP
    mlp: np.ndarray  # [layer]: the RMS of what the MLP outputs, before its post-norm
    # [layer]: what a block beside the MLP writes at <bos>, over what it writes at the median
    # token. It reads the stream R times smaller, so outputs R**2 times less, and the post-norm
    # divides by what the MLP outputs.
    at_bos: np.ndarray


def words(vocabulary: dict[str, int], text: str) -> list[int]:
    """The words of `text` that are tokens of `vocabulary` (see gemma.vocabulary), with a space
    before each: text as the pretrained tokenizer splits it, but for the rarer words."""
    return [vocabulary["▁" + word] for word in text.split() if "▁" + word in vocabulary]


def measure(pretrained_weights: dict, config: dict, tokens) -> Scales:
    """The `Scales` of the pretrained model of `pretrained_weights` (see checkpoint.read_weights)
    and `config`, on <bos> and then `tokens`: medians over `tokens`. In a model as wide as
    beside.widen makes it, its stream has the same RMS. Each is rounded to 3 digits, so that
    the weights do not depend on the order in which a machine adds numbers."""
    embedding = next(name for name in pretrained_weights if name.endswith("embed_tokens.weight"))
    prefix = embedding.removesuffix("embed_tokens.weight")
    weights = {name.removeprefix(prefix): tensor for name, tensor in pretrained_weights.items()}
    tokens = [config.get("bos_token_id", 2), *tokens]
    x = weights["embed_tokens.weight"][tokens] * math.sqrt(config["hidden_size"])
    rows = []
    for layer in range(len(config["layer_types"])):
        before_attention = np.sqrt((x**2).mean(axis=1))
        x = x + gemma.run_attention(weights, config, layer, x)
        before_mlp = np.sqrt((x**2).mean(axis=1))
        output = np.sqrt((gemma.mlp_output(weights, config, layer, x) ** 2).mean(axis=1))
        medians = [np.median(rms[1:]) for rms in (before_attention, before_mlp, output)]
        at_bos = (medians[1] / before_mlp[0]) ** 2 / (output[0] / medians[2])
        rows.append([float(f"{number:.3g}") for number in (*medians, at_bos)])
        x = x + gemma.run_block(weights, config, layer, x)
    return Scales(*np.array(rows).T)


@dataclass
class Step:
    """One part of a block: an MLP of the circuit, a copy of a signal, or a ONE."""

    name: str
    inputs: list[str]  # the signals that it reads, each once, in the row before
    outputs: list[str]  # the signals that it makes, in the block's own row
    cubes: dict[tuple[int, ...], tuple[float, ...]]  # {signs of a term: each output's value there}


def truth_cubes(m: MLP, outputs: list[str]) -> Step:
    """`m` as a Step that makes `outputs`: the cubes of its truth table (see lib.cubes)."""
    inputs = list(dict.fromkeys(m.inputs))  # an MLP may read a signal twice
    rule = f"next to a pretrained model, an MLP may read at most {MAX_STEP_INPUTS} signals"
    assert len(inputs) <= MAX_STEP_INPUTS, f"{m.name} reads {len(inputs)} signals: {rule}"
    cases = np.array(list(product([0, 1], repeat=len(inputs))), int).reshape(-1, len(inputs))
    values = m(cases[:, [inputs.index(name) for name in m.inputs]])
    halves = np.rint(2 * values[:, [m.outputs.index(name) for name in outputs]]) / 2
    return Step(m.name, inputs, outputs, cubes(tuple(map(tuple, halves.tolist()))))


def steps_of(circuit: Circuit) -> list[list[Step]]:
    """The steps of each block of `circuit`. Block d makes the signals of depth d that a block
    reads or that are outputs, copies each signal of less depth that a later block reads, and,
    unless it is the last, makes a ONE."""
    depth_of = depths(circuit)
    last = max(depth_of.values())
    made_earlier = [name for name in circuit.outputs if depth_of[name] < last]
    rule = f"its last block must make every output, and {made_earlier} are made earlier"
    assert not made_earlier, f"{circuit.name}: {rule}"
    last_read = {}  # the depth of the last block that reads each signal
    for m in circuit.mlps:
        for name in m.inputs:
            last_read[name] = max(last_read.get(name, 0), depth_of[m.outputs[0]])
    blocks = [[] for _ in range(last)]
    for m in circuit.mlps:
        kept = [name for name in m.outputs if name in last_read or name in circuit.outputs]
        blocks[depth_of[m.outputs[0]] - 1].append(truth_cubes(m, kept))
    for name, read_at in last_read.items():
        for depth in range(depth_of[name] + 1, read_at):
            copy = Step(f"copy {name}", [name], [name], {(1,): (1,), (-1,): (0,)})
            blocks[depth - 1].append(copy)
    for steps in blocks[:-1]:
        steps.append(Step(ONE, [], [ONE], {(): (1,)}))
    return blocks


@dataclass(frozen=True)
class Place:
    """Where a block of the circuit runs: beside the MLP of pretrained layer `layer`, or, if
    `own`, in a layer of its own just before that pretrained layer."""

    layer: int
    own: bool


def places(blocks: int, shareable: list[bool], own_every: int = OWN_EVERY) -> list[Place]:
    """Where each of `blocks` blocks runs. The last is beside the last pretrained MLP, and the
    others beside the MLPs before it, one each. But every `own_every`-th, the first ones if
    fewer pretrained layers are left than blocks, and those whose MLP is not `shareable`
    [layer], have layers of their own."""
    own = set(range(own_every, blocks, own_every))
    shared = [d for d in range(1, blocks + 1) if d not in own]
    own.update(shared[: max(0, len(shared) - len(shareable))])
    found, layer = [], len(shareable)
    for d in range(blocks, 0, -1):
        layer -= d not in own
        found.append(Place(layer, d in own or (d < blocks and not shareable[layer])))
    return found[::-1]


class Rows:
    """Where the stream holds each row. Row 0 is what the lift leaves: the inputs, and the ONE of
    each head of the copy (see `copy_heads`). Row d is what block d writes, but the last row,
    whose outputs are in the features of the code. The reference is the ONEs of the embedding.
    Block d reads row d - 1, so row d takes the first run of free features that is long enough,
    or new ones at the end. A feature is free until a row takes it, and again once a block in a
    layer of its own, of `own`, clears it: `cleared[d]` {feature: the row that it held}. The
    code is kept for the outputs. `layout` [row][feature] is for people."""

    def __init__(self, model: Transformer, blocks: list[list[Step]], own=frozenset()):
        first_row = lowered_layout(model)[0]  # ONE, the code, the other ONEs, the inputs
        code_end = 1 + len(model.circuit.outputs)
        self.code = list(range(1, code_end))
        self.reference = [f for f, name in enumerate(first_row) if name == ONE]
        to_lowered = lowered_features(model)
        self.head_one = {}  # {head: the feature of its ONE}
        self.one_of = {}  # {input: the feature of the ONE of the head that copied it}
        for h, head in enumerate(model.heads):
            written = np.flatnonzero(head[code_end:].any(axis=1)) + code_end  # its inputs
            inputs = [first_row[to_lowered[f]] for f in written]
            if inputs:
                self.head_one[h] = len(first_row)
                first_row = first_row + [f"{ONE} of head {h}"]
                self.one_of.update(dict.fromkeys(inputs, self.head_one[h]))
        self.feature_of = [{name: f for f, name in enumerate(first_row) if name in self.one_of}]
        self.ones = [list(self.head_one.values())]
        self.cleared = [{}]
        names = list(first_row)
        kept = set(self.reference + self.code)  # never cleared. held: the row in each feature
        held = [None if name is None and f not in kept else 0 for f, name in enumerate(first_row)]
        self.layout = [list(names)]
        for d, steps in enumerate(blocks[:-1], 1):
            dead = [f for f, row in enumerate(held) if row is not None and row < d - 1]
            cleared = {f: held[f] for f in dead if f not in kept} if d in own else {}
            for f in cleared:
                names[f] = held[f] = None
            self.cleared.append(cleared)
            signals = list(dict.fromkeys(n for step in steps for n in step.outputs if n != ONE))
            count = len(signals) + ONE_FEATURES
            start = free_run(held, count)
            names += [None] * (start + count - len(names))
            self.feature_of.append({name: start + i for i, name in enumerate(signals)})
            self.ones.append(list(range(start + len(signals), start + count)))
            for f, name in zip(range(start, start + count), signals + [ONE] * ONE_FEATURES):
                names[f], held[f] = name, d
            self.layout.append(list(names))
        outputs = model.circuit.outputs
        self.feature_of.append(dict(zip(outputs, self.code)))
        self.ones.append([])
        self.cleared.append({})
        self.layout.append(names[:1] + outputs + names[1 + len(outputs) :])
        self.width = len(names)
        self.layout = [row + [None] * (self.width - len(row)) for row in self.layout]

    def features(self, d: int) -> list[int]:
        """The features of row d: its signals, then its ONEs."""
        return [*self.feature_of[d].values(), *self.ones[d]]


def free_run(held: list, count: int) -> int:
    """The first feature of the first `count` features in a row that hold nothing, in `held`
    [feature], which grows with features that hold nothing if no such run is found."""
    start = 0
    for f, row in enumerate(held):
        if row is not None:
            start = f + 1
        elif f + 1 - start == count:
            return start
    held += [None] * (start + count - len(held))
    return start


def copy_heads(model: Transformer, rows: Rows, embedded: np.ndarray) -> Attention:
    """The attention of the copy, for a stream that holds `embedded` [feature]: the heads of
    lower_stream.lower_attention, each of which copies the code of a token that the circuit
    reads, and also the ONE of that token, to the head's ONE of row 0. The norms scale both alike,
    if differently at each token: a block reads each bit beside its ONE (see `step_units`). They
    leave the code of the token itself, which the lift erases, as they would not erase it exactly."""
    attention = lower_attention(model, rows.layout[0], embedded)  # its norms are made later
    attention.w_out[:, rows.code] = 0
    ones = rows.reference
    one_value = np.zeros((1, rows.width))
    one_value[0, ones] = KEY_VALUE_WEIGHT * one_sizes(len(ones)) / len(ones)  # read as a bit is
    w_out = np.concatenate([attention.w_out, np.zeros((*attention.w_out.shape[:2], 1))], axis=2)
    for h, f in rows.head_one.items():
        w_out[h, f, -1] = 1
    return replace(attention, w_value=np.vstack([attention.w_value, one_value]), w_out=w_out)


def lift(rows: Rows, before: np.ndarray, after: np.ndarray) -> Attention:
    """The attention of the lift: one head that attends to its own token, as that of
    beside.last_head, and copies each feature of row 0 onto itself, so that it holds `after`
    [feature], not `before`. The norms are for `write_own_attention`."""
    ones, lifted = rows.reference, rows.features(0)
    w_key = np.zeros((2 * ROPE_PAIRS, rows.width))
    w_key[:ROPE_PAIRS, ones] = KEY_VALUE_WEIGHT
    key_size = KEY_VALUE_WEIGHT * READ_SIZE * len(ones)  # as in lower_stream.lower_attention
    query_weight = top_score() / ROPE_PAIRS / key_size / READ_SIZE / len(ones)
    w_query = np.zeros((1, 2 * ROPE_PAIRS, rows.width))
    w_query[0][:, ones] = query_weight * lookback_query(0)[:, None]
    w_value = np.zeros((len(lifted), rows.width))
    w_value[range(len(lifted)), lifted] = KEY_VALUE_WEIGHT
    w_out = np.zeros((1, rows.width, len(lifted)))
    w_out[0, lifted, range(len(lifted))] = LIFT_GAIN * np.sign(after - before)[lifted]
    return Attention(w_query, w_key, w_value, w_out, *np.zeros((2, rows.width)))


def lift_mlp(rows: Rows, before, after, pretrained_rms: float, features: int) -> NormedBlock:
    """The MLP of the lift, in a stream of `features` features whose features of the circuit hold
    `before` [feature] and whose pretrained ones have the RMS `pretrained_rms`: a hidden unit
    that makes the reference hold `after`, and for each bit of the code, one that erases it.
    They share a gate, and an eraser outputs its bit, -1 or 1, times what the first outputs. So
    all that the MLP outputs is that unit's output times a number that the MLP knows, which the
    post-norm divides out at every token."""
    ones, code = rows.reference, rows.code
    stream_rms = math.sqrt(((before**2).sum() + features * pretrained_rms**2) / features)
    gate = on_stream(np.zeros((1, rows.width)), STEP_HIGH, ones)
    bits = np.zeros((len(code), rows.width))
    bits[range(len(code)), code] = STEP_HIGH / STEP_READ  # as the gate reads ONE
    w_out = np.zeros((rows.width, 1 + len(code)))
    w_out[ones, 0] = LIFT_GAIN * np.sign(after - before)[ones]
    w_out[code, range(1, 1 + len(code))] = -LIFT_GAIN
    pre_norm = np.zeros(rows.width)
    pre_norm[[*ones, *code]] = STEP_READ * stream_rms / before[[*ones, *code]]
    # Each output is LIFT_GAIN times the first unit's output, or minus that.
    post_norm = np.abs(after - before) * math.sqrt((len(ones) + len(code)) / features)
    units = ["reference", *(f"erase code bit {i}" for i in range(len(code)))]
    w_gate = np.tile(gate, (1 + len(code), 1))
    return NormedBlock(units, w_gate, np.vstack([gate, bits]), w_out, pre_norm, post_norm)


def write_own_attention(wide, layer: int, attention, before, after, pretrained_rms, read_size):
    """Write `attention` into `layer` of `wide`, a layer of the circuit's own, with norms for a
    stream whose features of the circuit are `before` [feature] and whose pretrained features
    have the RMS `pretrained_rms`. The pre-norm makes each feature that the heads read
    `read_size`, and the post-norm makes them write `after` - `before`, as in lower_stream.py."""
    features = wide.config["hidden_size"]
    stream_rms = math.sqrt(((before**2).sum() + features * pretrained_rms**2) / features)
    read = attention.w_value.any(axis=0) | attention.w_key.any(axis=0)
    written = attention.w_out.any(axis=(0, 2))
    pre_norm = np.zeros(len(before))
    pre_norm[read] = read_size * stream_rms / before[read]
    post_norm = np.abs(after - before) * written * math.sqrt(written.sum() / features)
    attention = replace(attention, pre_norm=pre_norm, post_norm=post_norm)
    gemma.write_attention(wide.weights, layer, attention, wide.config, norm_scale=1.0)


def on_stream(weights: np.ndarray, bias: float, ones: list[int]) -> np.ndarray:
    """lower.on_normed_stream for one unit, where each feature that a step reads is STEP_READ."""
    return on_normed_stream(weights, np.array([bias]), ones)[0] * READ_SIZE / STEP_READ


def step_units(steps: list[Step], d: int, rows: Rows) -> tuple[list, list, list]:
    """The hidden units of the steps of block d: their names, their gates on the normed stream
    and their output weights [feature]. A pair of units outputs OUT_WEIGHT times (high - low)
    times its value to each feature that it writes, where its term holds (see Steps)."""
    width = rows.width
    before, after = rows.feature_of[d - 1], rows.feature_of[d]
    no_weights = np.zeros((1, width))
    high = on_stream(no_weights, STEP_HIGH, rows.reference)
    low = on_stream(no_weights, STEP_LOW, rows.reference)
    # Weights that read the ONE beside each signal of row d - 1 as -STEP_GAIN / 2: in row 0, the
    # ONE of the head that copied the signal, and in the other rows, the ONEs of the row.
    if d == 1:
        one_beside = {name: np.zeros(width) for name in before}
        for name, f in rows.one_of.items():
            one_beside[name][f] = -STEP_GAIN / 2 / STEP_READ
    else:
        one_beside = dict.fromkeys(before, on_stream(no_weights, -STEP_GAIN / 2, rows.ones[d - 1]))
    names, gates, outs = [], [], []
    for step in steps:
        written = rows.ones[d] if step.outputs == [ONE] else [after[name] for name in step.outputs]
        for signs, value in step.cubes.items():
            # Half the gain for each literal, less half the gain for each on the ONE beside it:
            # the drop is 0 where the literals hold, and the gain for each that does not.
            rise = np.zeros(width)  # minus the drop
            for sign, name in zip(signs, step.inputs):
                if sign:
                    rise[before[name]] += STEP_GAIN / 2 / STEP_READ * sign
                    rise += one_beside[name]
            out = np.zeros(width)
            out[written] = OUT_WEIGHT * (2 * np.array(value) - 1)
            held = [f"{'+-'[sign < 0]}{name}" for sign, name in zip(signs, step.inputs) if sign]
            term = f"{step.name} if {' '.join(held) or 'always'}"
            names += [term + ", high", term + ", low"]
            gates += [high + rise, low + rise]
            outs += [out, -out]
    return names, gates, outs


def step_block(steps, d: int, rows: Rows, size, scales: tuple, features: int, loud: bool):
    """Block d, of `steps`, beside a pretrained MLP whose stream has the RMS R before it, and which
    outputs M, with (R, M) = `scales`, in a stream of `features` features. Row d - 1 and the
    reference are read, and row d written, at their sizes of `size` [feature]. If `loud`, the
    block is the last (see the top of this file)."""
    width = rows.width
    names, gates, outs = step_units(steps, d, rows)
    stream_rms, mlp_rms = scales
    written = rows.features(d)
    # If loud, all its outputs together are LOUD times all that the pretrained MLP outputs.
    output = LOUD * mlp_rms * math.sqrt(features / len(written)) if loud else QUIET * mlp_rms
    level = output / (OUT_WEIGHT * (STEP_HIGH - STEP_LOW))  # the value that makes a step `output`
    w_gate = np.array(gates)
    w_value = np.tile(on_stream(np.zeros((1, width)), level, rows.reference), (len(gates), 1))
    read = w_gate.any(axis=0) | w_value.any(axis=0)
    pre_norm = np.zeros(width)
    pre_norm[read] = STEP_READ * stream_rms / size[read]  # every feature is then STEP_READ
    # The post-norm divides by the RMS of what the MLP outputs, the pretrained one and the block.
    output_rms = math.sqrt(mlp_rms**2 + len(written) * output**2 / features)
    post_norm = np.zeros(width)
    post_norm[written] = size[written] * output_rms / output
    return NormedBlock(names, w_gate, w_value, np.array(outs).T, pre_norm, post_norm)


def own_block(steps, d: int, rows: Rows, size, stream_rms: float, held: dict, features: int):
    """Block d, of `steps`, in a layer of its own, where the stream of `features` features has the
    RMS `stream_rms`. It reads and writes as `step_block`, at the sizes of `size` [feature], and
    clears the features of `held` {feature: the size of what it holds}. Before the post-norm, a
    step outputs 1, an eraser what its feature holds over the size that the post-norm writes 1
    as, and the anchor ANCHOR times the squares of all those. The erasers and the anchor share
    the gate `high`: so the post-norm divides by a number that the block knows, and an eraser
    takes away what its feature holds, at whatever size a block beside a pretrained MLP wrote it."""
    width = rows.width
    names, gates, outs = step_units(steps, d, rows)
    no_weights = np.zeros((1, width))
    high = on_stream(no_weights, STEP_HIGH, rows.reference)
    level = 1 / (OUT_WEIGHT * (STEP_HIGH - STEP_LOW))  # the value that makes a step 1
    values = [on_stream(no_weights, level, rows.reference)] * len(gates)
    written = rows.features(d)
    target = size.copy()  # what the post-norm writes 1 as
    read_size = size.copy()
    for f, old in held.items():
        read_size[f] = old
        target[f] = target[f] if f in written else old
        names.append(f"clear f{f}")
        gates.append(high)
        values.append(np.zeros(width))
        values[-1][f] = old / (target[f] * STEP_HIGH * STEP_READ * OUT_WEIGHT)
        outs.append(np.zeros(width))
        outs[-1][f] = -OUT_WEIGHT
    square = len(written) + sum((old / target[f]) ** 2 for f, old in held.items())
    anchor = math.sqrt(ANCHOR * square / ANCHOR_ROWS)  # in each anchor row
    names.append("anchor")
    gates.append(high)
    values.append(on_stream(no_weights, anchor / (STEP_HIGH * OUT_WEIGHT), rows.reference))
    w_out = np.zeros((width + ANCHOR_ROWS, len(names)))
    w_out[:width, :-1] = np.array(outs).T
    w_out[width:, -1] = OUT_WEIGHT
    w_gate, w_value = np.array(gates), np.array(values)
    read = w_gate.any(axis=0) | w_value.any(axis=0)
    pre_norm = np.zeros(width)
    pre_norm[read] = STEP_READ * stream_rms / read_size[read]
    changed = [*written, *held]
    post_norm = np.zeros(width)
    post_norm[changed] = target[changed] * math.sqrt((1 + ANCHOR) * square / features)
    return NormedBlock(names, w_gate, w_value, w_out, pre_norm, post_norm)


def wide_layers(where: list[Place], pretrained_layers: int) -> list[tuple[str, int]]:
    """The layers of the wide model: ("copy", 0), ("lift", 1), ("pretrained", layer) or ("own",
    d), for block d in a layer of its own. The lift is right before block 1."""
    layers = [("copy", 0)]
    for layer in range(pretrained_layers):
        if where[0].layer == layer:
            layers.append(("lift", 1))
        layers += [("own", d) for d, place in enumerate(where, 1) if place == Place(layer, True)]
        layers.append(("pretrained", layer))
    return layers


def wide_model(
    model: Transformer, pretrained_weights: dict, config: dict, sample, own_every=OWN_EVERY
) -> beside.WideModel:
    """The pretrained model of `pretrained_weights` and `config`, as beside.widen takes them,
    with the blocks of the ideal transformer `model` next to its last layers, and every
    `own_every`-th block in a layer of its own (see `places`). `sample` is tokens to measure its
    stream on (see `measure`): text such as it will be given. A layer has as many hidden units as
    the one that needs the most, rounded up to a multiple of HIDDEN_MULTIPLE: the pretrained
    model's are the last of a pretrained layer, the circuit's the first."""
    circuit, name = model.circuit, model.circuit.name
    tokens = config["vocab_size"]
    assert len(model.codes) == tokens, f"{name} needs a code for each of the {tokens} tokens"
    heads = config["num_attention_heads"]
    assert len(model.heads) <= heads, f"{name} reads more tokens than a pretrained layer has heads"
    values = sample_values(circuit, model.codes)
    check_sampled_values(circuit, values)  # among others: an MLP reads only bits, as a step does
    is_half = np.array([np.isclose(values[output], 1 / 2) for output in circuit.outputs])
    together = (is_half.all(axis=0) | ~is_half.any(axis=0)).all()
    assert together, f"{name}: where one output is 1/2, every output must be 1/2"
    blocks = steps_of(circuit)
    scales = measure(pretrained_weights, config, sample)
    where = places(len(blocks), list(scales.at_bos >= AT_BOS), own_every)
    rows = Rows(model, blocks, {d for d, place in enumerate(where, 1) if place.own})
    features = math.ceil((rows.width + config["hidden_size"]) / heads) * heads  # see beside.py
    # The RMS of the stream where each block reads, at the median token. Block d + 1 reads row d.
    stream_rms = [(scales.before_attention if p.own else scales.before_mlp)[p.layer] for p in where]
    row_size = [SHARE * rms for rms in stream_rms]
    code_size = beside.OUTPUT_SIZE * math.sqrt(features / beside.REFERENCE_FEATURES)
    reference_size = REFERENCE * scales.before_mlp[-1] * one_sizes(ONE_FEATURES)

    def sizes(d: int) -> np.ndarray:  # [feature]: what block d reads and writes are, at the median
        size = np.zeros(rows.width)
        size[rows.features(d - 1)] = row_size[d - 1]
        size[rows.features(d)] = row_size[d] if d < len(blocks) else code_size
        size[rows.reference] = reference_size
        return size

    normed = []
    for d, (steps, place) in enumerate(zip(blocks, where), 1):
        if place.own:
            held = {f: row_size[row] for f, row in rows.cleared[d].items()}
            normed.append(own_block(steps, d, rows, sizes(d), stream_rms[d - 1], held, features))
        else:
            layer_scales = (scales.before_mlp[place.layer], scales.mlp[place.layer])
            last = d == len(blocks)
            normed.append(step_block(steps, d, rows, sizes(d), layer_scales, features, last))
    units = [len(block.units) for block in normed]
    shared = max(count for count, place in zip(units, where) if not place.own)
    hidden_units = max(config["intermediate_size"] + shared, *units)
    hidden_units = -(-hidden_units // HIDDEN_MULTIPLE) * HIDDEN_MULTIPLE  # the rest are zeros
    layers = wide_layers(where, len(config["layer_types"]))
    new_layers = [index for index, (kind, _) in enumerate(layers) if kind != "pretrained"]
    wide = beside.widen(pretrained_weights, config, features, hidden_units, new_layers)
    # The embedding holds the code and the ONEs small, as the pretrained features are small there.
    embedded = np.zeros(rows.width)
    embedded[rows.reference] = CODE_SIZE * one_sizes(ONE_FEATURES)
    embedded[rows.code] = CODE_SIZE
    embedding = lower_embedding(model, embedded)
    embedding[:, rows.code] *= CODE_SIZE / BIT_SIZE
    wide.weights["embed_tokens.weight"][:, : embedding.shape[1]] = embedding / math.sqrt(features)
    copied = embedded.copy()  # the copy writes the inputs and their ONEs small
    copied[rows.features(0)] = CODE_SIZE
    copy = copy_heads(model, rows, embedded)
    write_own_attention(wide, 0, copy, embedded, copied, scales.before_attention[0], READ_SIZE)
    lifted = copied.copy()  # the heads of the lift make row 0 large
    lifted[rows.features(0)] = sizes(1)[rows.features(0)]
    raised = lifted.copy()  # and its MLP makes the reference, and erases the code
    raised[rows.reference] = reference_size
    raised[rows.code] = 0
    lift_layer = layers.index(("lift", 1))
    rms = scales.before_attention[where[0].layer]  # of the pretrained stream before the lift
    # The lift reads its features small, so that its pre-norm weights are not too large.
    heads = lift(rows, copied, lifted)
    write_own_attention(wide, lift_layer, heads, copied, lifted, rms, beside.HEAD_READ_SIZE)
    lift_block = lift_mlp(rows, lifted, raised, rms, features)
    slots = [("own", d) if p.own else ("pretrained", p.layer) for d, p in enumerate(where, 1)]
    layer_of = [layers.index(slot) for slot in slots]
    block_at = dict(zip(layer_of, normed)) | {lift_layer: lift_block}
    for layer, block in block_at.items():
        gemma.write_block(wide.weights, layer, block, norm_scale=1.0)
    wide.weights["norm.weight"][rows.code] = beside.OUTPUT_NORM * BIT_SIZE / CODE_SIZE
    gemma.finish(wide.weights, wide.config)
    row = 0  # the last row written, after each layer
    wide.names = {"features": [], "hidden": []}
    for layer in range(len(layers)):
        row += layer in layer_of
        wide.names["features"].append(rows.layout[row])
        wide.names["hidden"].append(block_at[layer].units if layer in block_at else [])
    return wide


def check(wide, model: Transformer, tokens):
    """Check on `tokens` that where the ideal transformer `model` names the next token, so does
    `wide`, a beside.WideModel of `wide_model` (see gemma.check_next_tokens)."""
    streams = gemma.run(wide.weights, wide.config, tokens)
    gemma.check_next_tokens(wide.weights, wide.config, model, tokens, streams[-1])
