"""Step 13, across positions: a circuit that reads a whole text, beside Gemma 3 (see beside.py).

Every position of a transformer runs the same weights, and only a head moves numbers from one
position to another. So a computation on a text is split in three: what a position makes of
the tokens next to it, what it makes of that and of one position that all share, and what the
sums over the last 16 positions give. The functions follow this order:

- Circuit. An `Across` is three circuits. `first` runs at every position, on the codes of
  the last few tokens. `part` runs at every position too: it reads the outputs of `first` at
  its own position and those at the marked position, where the output `mark` of `first` is 1.
  A sum adds outputs of `part`, times whole numbers, over the last 16 positions. `tail` reads
  the sums and makes the code of the next token.
- Text. A text begins with a start token, <bos> in Gemma, and holds no other. A head that
  looks further back than the text reaches reads the start token, which gives nothing to a
  sum, and the finding head reads its own position where none is marked yet. So the circuit
  has a value at every position of a text (see `Across.values`, `attended_positions`). One
  that should answer once, after `length` tokens, must itself give no output elsewhere (see
  lib.table): a sum can tell it how far the start is.
- Levels. A sum is a whole number, not a bit. The stream holds it as it holds a bit, as
  2 * sum - 1, which is odd: this is its level. A level feature has the size LEVEL_SIZE, an
  eighth of that of a bit, so that a level of 8 is as large as a bit.
- Steps. The only MLPs that read sums are those of the tail that read its inputs: the steps
  (see `step`). They are not among the MLPs of the Across, which all read only bits, so
  the rules of lower_stream.check_sampled_values hold for it as for any circuit.
- Ideal transformer. Heads come before some of its blocks, and add to what the block reads
  (see `across_layout`, `later_heads`). The finding head, before `part`, copies outputs of `first`
  from the marked position. The summing heads come before the block of the steps, in two
  stages: four heads add up the outputs of `part` at the last 4 positions, and three add the
  levels that they find 4, 8 and 12 positions back to that of their own position.
- Keys. A real head scores every token. Its key reads ONE and one bit, and a token that the
  bit sets apart scores the same wherever it is (see `lookback`). By `start`, a start token
  scores below the token that a head looks back for and above every other. By `mark`, the
  marked token scores highest for the finding head.
- Lowered heads. The post-norm of the heads of a layer divides by the RMS of what they
  write, and levels differ from text to text. So every head also writes a large constant
  to rows beyond the layout, which the post-norm multiplies by 0 as it does a dropped row:
  the RMS then hardly moves (see `lower_heads`).
- Lowering. `lower_across` lowers the blocks as lower.lower does, with norms for the values
  of `sample_values`. The block of the steps writes an emptied level at LEVEL_WRITE_SIZE: its
  erasers of levels then add little to the RMS that its post-norm divides by, and its erasers
  of bits keep that RMS steady.
- Limits. Nothing between `part` and a step restores a bit, so a level adds up the errors of
  the outputs of `part`, and an output that is a share too large is so at all 16 positions:
  the weights of a sum should be few and small, and a sum stands less noise than a table. A
  tail can make the bit of a step exact again with a gate, as examples/matrix.py does. Near
  the start of a text many heads read the start token: what its outputs give is taken off
  again, but not their errors, so a level is least exact there. The norms are for levels as
  large as random tokens give them, and nearer the start the levels are smaller, and so is
  the RMS that a norm divides by. Gemma 3 270M's own features, as large at every token, hold
  that RMS steady. Those of beside.TINY_GEMMA are too small to (see beside.GemmaSizes):
  beside it a step bit there is off by up to 0.13 of a bit, until a gate makes it exact. A
  second start token, or a second mark, divides a head between two tokens, and a head sees
  the last 512 tokens. The heads are for Gemma 3: Gemma 4 normalizes the values of a head.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from . import beside, checkpoint, gemma, lower_stream
from .check import expected_stream
from .circuit import MLP, Circuit, mlp
from .layout import ONE, Layout, layout
from .lower import Change, Lowered, lower_block
from .lower_stream import ATTENTION_MARGIN, BIT_SIZE, KEY_VALUE_WEIGHT, READ_SIZE, ROPE_PAIRS
from .transformer import Transformer, attention_heads, block

HEADS = 4  # the heads of a layer of Gemma 3: one layer of heads adds up this many positions
POSITIONS = HEADS**2  # the positions that a sum is over: two layers of heads add them up
# The heads of a layer share one value, of 256 dimensions in Gemma 3 270M. One layer adds up
# at most this many sums, a dimension each: the other dimensions are for ONE (see `lower_heads`).
SUMS_A_LAYER = 224
MARKED = "marked"  # where a head attends, in place of how far back: to the marked token
LEVEL_SIZE = BIT_SIZE / 8  # the size of a level feature: a level of 8 is as large as a bit
LEVEL_WRITE_SIZE = 4 * BIT_SIZE  # the size at which a level is erased: its eraser outputs a 32nd
STEADY = 400.0  # the squares of the steady rows, over the mean of those of what the heads add
STEADY_ROWS = 16  # the rows beyond the layout that get the constant: more rows, smaller weights
SAMPLE_TEXTS = 8  # the texts of `sample_values`: all positions of a text share its marked token
# The error that `save` allows in a feature, as a share of BIT_SIZE: twice gemma.CHECK_TOLERANCE.
CHECK_TOLERANCE = 0.1  # a step bit is off by half the error of its level, until a table reads it
TINY_CHECK_TOLERANCE = 0.15  # beside beside.TINY_GEMMA, whose levels are less exact (see Limits)


@dataclass
class Across(Circuit):
    """A circuit that reads a whole text (see the top of this file). Its inputs are the code
    of one token, as `first` names that of its own token, and its outputs are those of the
    tail. Its `mlps` are those of `first`, of `part`, and of the tail but for the steps. An
    input of `part` that is an output of `first` at its own position has the name of that."""

    first: Circuit  # it runs at every position, on the codes of the last few tokens
    part: Circuit  # it reads the outputs of `first` at its own position, then at the marked one
    weights: np.ndarray  # [sum, output of `part`]: whole numbers
    tail: Circuit  # its inputs are the sums, and its outputs the code of the next token
    length: int  # the tokens of a text after which the circuit answers: the norms are made there

    def start_bit(self) -> int:
        """The bit of the code of its own token that `first` copies to `start`."""
        maker = next(m for m in self.first.mlps if m.outputs == ["start"])
        return self.inputs.index(maker.inputs[0])

    def found(self) -> dict[str, str]:
        """For each input of `part` that the finding head fills, the output of `first` that
        the head copies from the marked position. An input that `part` does not use is left out."""
        used = {name for m in self.part.mlps for name in m.inputs}.union(self.part.outputs)
        from_marked = self.part.inputs[len(self.first.outputs) :]
        return {name: of for name, of in zip(from_marked, self.first.outputs) if name in used}

    def stages(self) -> list[tuple[int, list[int]]]:
        """The layers of summing heads, in order. For each: the number of positions that its
        sums are over once it has added, and which sums they are. Sums that do not fit in
        one layer are added up in groups, the one of fewer than SUMS_A_LAYER sums first:
        later heads read through pre-norms that see its levels, and few levels move them little."""
        count = len(self.tail.inputs)
        ends = np.arange(count % SUMS_A_LAYER or SUMS_A_LAYER, count, SUMS_A_LAYER)
        groups = np.split(np.arange(count), ends)
        return [(span, group.tolist()) for group in groups for span in (HEADS, POSITIONS)]

    def levels(self, span: int) -> list[str]:
        """The names of the sums over the nearest `span` positions: those of the inputs of
        the tail, with @ and the span unless the sums are over all POSITIONS."""
        return [name if span == POSITIONS else f"{name}@{span}" for name in self.tail.inputs]

    def steps(self) -> list[MLP]:
        """The MLPs of the tail that read sums."""
        return [m for m in self.tail.mlps if set(m.inputs).intersection(self.tail.inputs)]

    def values(self, inputs) -> dict[str, np.ndarray]:
        """The value of every signal, by name, at each position of one text. `inputs`
        [position, bit] are the codes of its tokens, in order: the rows are not cases apart,
        as those of Circuit.values are. A sum is a whole number, over the last POSITIONS
        positions but for a start token. The other signals are those of the position itself."""
        codes = np.asarray(inputs, float)
        read = len(self.first.inputs) // codes.shape[1]  # the tokens that `first` reads
        last_codes = [codes[attended_positions(back, len(codes))] for back in range(read)]
        values = self.first.values(np.hstack(last_codes[::-1]))  # the oldest token first
        made = np.array([values[name] for name in self.first.outputs]).T  # [position, output]
        found = made[attended_positions(MARKED, len(codes), values["mark"] > 1 / 2)]
        values |= self.part.values(np.hstack([made, found]))
        given = np.array([values[name] for name in self.part.outputs]).T @ self.weights.T
        given[values["start"] < 1 / 2] = 0  # a start token gives nothing to a sum
        sums = np.zeros_like(given)  # [position, sum]: over the positions so far, nearest first
        for back in range(POSITIONS):
            sums = sums + given[attended_positions(back, len(codes))]
            if back + 1 == HEADS:
                values |= zip(self.levels(HEADS), sums.T)
        return values | self.tail.values(sums)


def attended_positions(back, count: int, marks=None) -> np.ndarray:
    """The position that a head attends to, at each of the `count` positions of a text. A head
    that looks `back` positions back attends to the first position where the text does not
    reach so far. The finding head, whose `back` is MARKED, attends to the last position so
    far that `marks` [position] marks, or else to its own."""
    positions = np.arange(count)
    if back != MARKED:
        return np.maximum(positions - back, 0)
    last_marked = np.maximum.accumulate(np.where(marks, positions, -1))
    return np.where(last_marked < 0, positions, last_marked)


def across(first: Circuit, part: Circuit, weights, tail: Circuit, length: int) -> Across:
    """The circuit of the top of this file. `first` is traced on the codes of the last few
    tokens, the oldest first. Two of its outputs are named "start" and "mark": `start` copies
    a bit of the code of its own token that is 0 only for the token that begins a text, and
    `mark` is 1 at one position of a text. `part` is traced on two lists, each as long as
    the outputs of `first`: those at its own position, then those at the marked position.
    Sum i adds the outputs of `part` times `weights[i]`, and the sums are the inputs of
    `tail`. An MLP of the tail that reads sums is a step: it reads only sums. The other MLPs
    make the outputs. The circuit answers after `length` tokens of a text."""
    name = tail.name
    count = len(first.outputs)
    weights = np.asarray(weights)
    shape = (len(tail.inputs), len(part.outputs))
    whole = weights.shape == shape and np.array_equal(weights, np.rint(weights))
    assert whole, f"{name}: the weights must be whole numbers, [sum, output of the part]: {shape}"
    own = dict(zip(part.inputs[:count], first.outputs))  # an input of the part: what it is
    mlps = [replace(m, inputs=[own.get(i, i) for i in m.inputs]) for m in part.mlps]
    outputs = [own.get(output, output) for output in part.outputs]
    part = replace(part, inputs=first.outputs + part.inputs[count:], outputs=outputs, mlps=mlps)
    sums = set(tail.inputs)
    mlps = first.mlps + part.mlps + [m for m in tail.mlps if not sums.intersection(m.inputs)]
    code = first.inputs[-len(tail.outputs) :]  # the code of the token of the position
    circuit = Across(name, code, tail.outputs, mlps, first, part, weights, tail, length)
    twice = f"must read the {count} outputs of {first.name} twice, and use one of the marked"
    assert len(part.inputs) == 2 * count and circuit.found(), f"{name}: {part.name} {twice}"
    makers = [m for m in first.mlps if m.outputs == ["start"] and len(m.inputs) == 1]
    copies = [m.inputs[0] in code and m([[0], [1]]).tolist() == [[0], [1]] for m in makers]
    rule = 'must have the outputs "mark" and "start", a copy of a bit of the code of its token'
    assert {"start", "mark"}.issubset(first.outputs) and copies == [True], f"{first.name} {rule}"
    mixed = [m.name for m in circuit.steps() if not sums.issuperset(m.inputs)]
    assert not mixed, f"{mixed} read sums and bits: an MLP that reads a sum may read only sums"
    names = first.inputs + part.inputs[count:] + circuit.levels(HEADS) + tail.inputs
    names += [output for m in first.mlps + part.mlps + tail.mlps for output in m.outputs]
    shared = f"{first.name}, {part.name} and {tail.name} must not share a name"
    assert len(set(names)) == len(names), f"{name}: {shared}"
    by_bits = {output for m in mlps for output in m.outputs}
    made = "each output must be made by an MLP that reads bits: of a step, return lib.or_([y])"
    assert by_bits.issuperset(tail.outputs), f"{name}: {made}"
    return circuit


def step(total, name="step"):
    """The bit [`total` >= 0], for a sum across positions. With z the sum, it is
    relu(z + 1) - relu(z): two hidden units that differ by 1 when z >= 0 and are both 0 when
    z <= -1. The gates of lib.threshold_gate grow four times as fast with z. A model that
    computes in bf16 keeps 8 significant bits of each gate, and loses their difference four
    times as soon. The value of both units is the constant 1."""
    return mlp([total], [[1]] * 2, [1, 0], [[0]] * 2, [1, 1], [[1, -1]], name)[0]


@dataclass
class AcrossTransformer(Transformer):
    """The ideal transformer of an Across. `heads` copy the codes that `first` reads. The
    heads of `later` add to the stream that a block reads, which then holds its row of
    `reads` in place of the row of the layout before it."""

    # By the number of a block, the heads before it: the features that they add to, and for
    # each head, by how far back it attends, or MARKED, its weights [i, g]: to the i-th of
    # those features, from feature g of the token that it attends to.
    later: dict[int, tuple[list[int], dict]]
    reads: dict[int, list[str | None]]  # by the number of such a block, the row that it reads
    start_token: int  # the token that begins a text

    def run(self, tokens) -> list[np.ndarray]:
        """The stream for the tokens of a text, after the copying heads and after each block
        (see Transformer.run). Each head reads the position of `attended_positions`."""
        x = Transformer.run(replace(self, heads=[], blocks=[]), tokens)[0]  # the embedded tokens
        copied = [x[attended_positions(h, len(x))] @ head.T for h, head in enumerate(self.heads)]
        streams = [x + sum(copied)]
        mark = self.layout[min(self.later) - 1].index("mark")  # the finding head reads it
        for depth, ideal in enumerate(self.blocks, 1):
            x = streams[-1].copy()
            features, heads = self.later.get(depth, ([], {}))
            for back, head in heads.items():
                attended = attended_positions(back, len(x), streams[-1][:, mark] > 0)
                x[:, features] += streams[-1][attended] @ head.T
            streams.append(x + ideal(x))
        return streams


def free_features(rows: list[list[str | None]], count: int, taken: set[int]) -> list[int]:
    """`count` features that are empty in every row of `rows` and not in `taken`: the first
    such, and new ones after the last feature if they are too few."""
    width = len(rows[0])
    free = [f for f in range(width) if f not in taken and all(row[f] is None for row in rows)]
    return (free + list(range(width, width + count)))[:count]


def with_names(row: list[str | None], features, names: list[str]) -> list[str | None]:
    """`row` with `names` in `features`, and wider if they are beyond its last feature."""
    row = row + [None] * (max(features) + 1 - len(row))
    for feature, name in zip(features, names):
        row[feature] = name
    return row


def across_layout(circuit: Across) -> tuple[Layout, dict[int, list[str | None]]]:
    """The layout of the ideal transformer of `circuit`, and the row that a block after
    heads reads, by the number of the block. What heads add takes features that the block
    before them neither read nor wrote, so that no block erases there a second time, and
    none of the code. The summing heads read `start`: it stays until the block of the steps."""
    first, part, tail = circuit.first, circuit.part, circuit.tail
    bits = len(circuit.outputs)
    code = set(range(1, 1 + bits))
    kept = {name for m in first.mlps for name in m.inputs}.union(first.outputs)
    rows = layout(first, [ONE] + [None] * bits + [n for n in first.inputs if n in kept], {})
    found = list(circuit.found())
    reads = {len(rows): with_names(rows[-1], free_features(rows[-2:], len(found), code), found)}
    rows += layout(replace(part, outputs=part.outputs + ["start"]), reads[len(rows)], {})[1:]
    last_read = reads.get(len(rows) - 1, rows[-2])  # by the last block of `part`
    levels = free_features([last_read, rows[-1]], len(tail.inputs), code)
    for number, (span, group) in enumerate(circuit.stages()):
        if number:  # the block between two layers of heads changes nothing
            rows.append(reads[len(rows)])
        names = [circuit.levels(span)[i] for i in group]
        reads[len(rows)] = with_names(rows[-1], [levels[i] for i in group], names)
    step_bits = [name for m in circuit.steps() for name in m.outputs]
    emptied = [name if name == ONE else None for name in reads[len(rows)]]
    features = free_features([reads[len(rows)]], len(step_bits), code)
    rest = circuit.mlps[len(first.mlps) + len(part.mlps) :]  # the MLPs of the tail after the steps
    rest = Circuit(tail.name, step_bits, tail.outputs, rest)
    reserved = {name: 1 + i for i, name in enumerate(tail.outputs)}
    rows += layout(rest, with_names(emptied, features, step_bits), reserved)
    width = max(len(row) for row in rows)
    rows = [row + [None] * (width - len(row)) for row in rows]
    return rows, {depth: row + [None] * (width - len(row)) for depth, row in reads.items()}


def later_heads(circuit: Across, before: list[str | None], after: list[str | None], of_start):
    """The heads that turn a stream that holds `before` into one that holds `after`, as
    AcrossTransformer.later holds them. The finding head copies outputs of `first`. A head
    of the second stage adds a level and 1. A head of the first stage adds the weighted
    outputs of `part`, each held as 2 * bit - 1: four heads add twice the sum, minus four
    times the sum of the weights, and the first of them adds a constant that leaves
    2 * sum - 1. Such a head must add as much for a start token as for a token whose outputs
    are all 0. `of_start` [output] is what `part` makes of a start token: the head takes
    what those bits add off again, with weights on ONE and on `start` that cancel elsewhere."""
    features = [f for f, name in enumerate(after) if name != before[f]]
    names = [after[f] for f in features]
    weights = np.zeros((len(features), len(after)))
    found = circuit.found()
    if names[0] in found:  # the finding head
        weights[range(len(names)), [before.index(found[name]) for name in names]] = 1
        return features, {MARKED: weights}
    if names[0] in circuit.tail.inputs:  # the second stage
        weights[range(len(names)), features] = 1
        weights[:, 0] = 1
        return features, {HEADS * h: weights for h in range(1, HEADS)}
    sums = [circuit.levels(HEADS).index(name) for name in names]  # the first stage
    added = circuit.weights[sums]  # [sum of this layer, output of `part`]
    for output, name in enumerate(circuit.part.outputs):
        weights[:, before.index(name)] += added[:, output]
    weights[:, before.index("start")] += added @ of_start
    weights[:, 0] -= added @ of_start
    with_constant = weights.copy()
    with_constant[:, 0] += HEADS * added.sum(axis=1) - 1
    return features, {0: with_constant} | {h: weights for h in range(1, HEADS)}


def transformer(circuit: Across, codes: dict[int, list[int]]) -> AcrossTransformer:
    """The ideal transformer that runs `circuit` on the tokens of `codes`, {token: its code},
    as transformer.transformer makes that of a plain circuit, on the rows of `across_layout`.
    A block holds the MLPs that make what its row of the layout has and the row before lacks."""
    rows, reads = across_layout(circuit)
    bits = len(circuit.outputs)
    blocks = []
    for depth in range(1, len(rows)):
        before = reads.get(depth, rows[depth - 1])
        new = set(rows[depth]).difference(before)
        mlps = [m for m in circuit.mlps + circuit.steps() if m.outputs[0] in new]
        blocks.append(block(mlps, before, rows[depth]))
    tokens, bit = list(codes), circuit.start_bit()
    starts = [token for token in tokens if not codes[token][bit]]
    assert len(starts) == 1, f"{circuit.name}: one token must begin a text, and these do: {starts}"
    start = starts[0]
    alone = circuit.values([codes[start]])  # a text of one token
    of_start = np.array([alone[name][0] for name in circuit.part.outputs])
    later = {d: later_heads(circuit, rows[d - 1], row, of_start) for d, row in reads.items()}
    embedding = np.zeros((max(tokens) + 1, 1 + bits))  # as transformer.transformer makes it
    embedding[tokens, 0] = 1
    embedding[tokens, 1:] = 2 * np.array([codes[token] for token in tokens]) - 1
    copying = attention_heads(circuit.first.inputs, rows[0], bits)
    return AcrossTransformer(circuit, codes, rows, embedding, copying, blocks, later, reads, start)


def lookback(offsets, ones, width: int, bit: int, apart: int):
    """The queries [head, dimension, feature] and the key [dimension, feature] of heads that
    attend to the tokens `offsets` positions back, in a stream of `width` features whose
    features `ones` hold ONE. The feature `bit` holds a bit, and a token where that bit is
    `apart` is set apart: it scores the same for every head, wherever it is. With 0 it is a
    start token, which scores halfway between the token so far back and every other. With 1
    it is the marked token, which scores ATTENTION_MARGIN more than the token so far back.

    A key has one more pair of dimensions than that of lower_stream.lower_attention, the
    slow pair: the last pair of a head, which RoPE turns by under 0.06 radians over the 512
    tokens that a head sees. Its first pairs read ONE and the bit, so that the two cancel at
    a token that is set apart, and its slow pair so that they cancel at any other token: a
    key is in the slow pair alone, or in the first pairs alone. A query reads only ONE. Its
    first pairs are lower_stream.lookback_query, so large that the token `offset` back
    scores top_score() if it is not set apart. Gemma makes every key as long, and
    gemma.write_attention takes that length from a key whose features are all READ_SIZE: the
    queries are made for it. A key in the first pairs has its length in ROPE_PAIRS
    dimensions, hence the square root."""
    pairs = ROPE_PAIRS + 1
    sign = 1 - 2 * apart  # the bit of a token that is not set apart, as the stream holds it
    w_key = np.zeros((2 * pairs, width))
    w_key[:pairs, ones] = KEY_VALUE_WEIGHT / len(ones)
    w_key[:pairs, bit] = [sign * KEY_VALUE_WEIGHT] * ROPE_PAIRS + [-sign * KEY_VALUE_WEIGHT]
    key_length = READ_SIZE * np.linalg.norm(w_key.sum(axis=1))
    to_weight = 1 / key_length / READ_SIZE / len(ones)  # from a score to each weight of a query
    top = lower_stream.top_score()
    score = top + ATTENTION_MARGIN if apart else top - ATTENTION_MARGIN / 2  # of a token set apart
    w_query = np.zeros((len(offsets), 2 * pairs, width))
    w_query[:, ROPE_PAIRS, ones] = score * to_weight
    first_pairs = np.r_[:ROPE_PAIRS, pairs : pairs + ROPE_PAIRS]  # the first of each, the second
    turned = top / math.sqrt(ROPE_PAIRS) * to_weight
    for h, offset in enumerate(offsets):
        query = turned * lower_stream.lookback_query(offset)
        w_query[h][np.ix_(first_pairs, ones)] = query[:, None]
    return w_query, w_key


def lower_heads(ideal, to_lowered: np.ndarray, change: Change, values: dict, mean_square: dict):
    """Lower `ideal`, the heads before one block as AcrossTransformer.later holds them.
    `to_lowered` is the lowered feature of each feature of the ideal transformer, `change`
    what the heads change in the stream (see lower.Change), and `values` those of
    `sample_values`, with their mean squares `mean_square`.

    A value has one dimension for each feature that the heads add to: it reads what one
    head adds there, but for a constant. It also has dimensions that read every ONE feature.
    Each is worth as many bits as there are ONE features, whatever the head attends to. A
    head adds its constant from the first of them, and writes them all to the steady rows,
    whose squares are STEADY times `expected`: the mean over the samples of the squares of
    what the heads add, in bits. Levels three times as large as most then move the RMS that
    the post-norm divides by 1%, and its weight turns one bit into the size of the feature.
    The finding head adds bits, whose squares never differ, and gets steady rows all the same."""
    features, heads = ideal
    written = to_lowered[features]
    width, count, ones = len(change.after), len(features), change.ones
    adds = np.array(list(heads.values()))  # [head, written feature, feature that it reads]
    added = expected_stream(change.after, values) - expected_stream(change.before, values)
    expected = float((added**2).sum(axis=1).mean())
    if MARKED in heads:  # the finding head looks no position back, and for the marked token
        w_query, w_key = lookback([0], ones, width, change.before.index("mark"), 1)
    else:
        w_query, w_key = lookback(list(heads), ones, width, change.before.index("start"), 0)
    # A steady row gets the same from each ONE dimension of each head: at most 1 times it.
    steady = math.sqrt(STEADY * expected / STEADY_ROWS)  # what each steady row holds, in bits
    one_dimensions = math.ceil(steady / (len(heads) * len(ones)))
    w_value = np.zeros((count + one_dimensions, width))
    w_value[:count, to_lowered[1:]] = KEY_VALUE_WEIGHT * adds[0][:, 1:]  # the same in every head
    w_value[count:, ones] = KEY_VALUE_WEIGHT
    w_out = np.zeros((len(heads), width + STEADY_ROWS, count + one_dimensions))
    w_out[:, written, range(count)] = 1
    w_out[:, written, count] = adds[:, :, 0] / len(ones)
    w_out[:, width:, count:] = steady / (len(heads) * one_dimensions * len(ones))
    read = w_value.any(axis=0) | w_key.any(axis=0)
    square = lower_stream.stream_square(change.before, change.size_before, mean_square)
    pre_norm = np.zeros(width)
    pre_norm[read] = READ_SIZE / change.size_before[read] * math.sqrt(square / width)
    post_norm = np.zeros(width)
    post_norm[written] = change.write_size[written] * math.sqrt((STEADY + 1) * expected / width)
    return lower_stream.Attention(w_query, w_key, w_value, w_out, pre_norm, post_norm)


def sample_values(model: AcrossTransformer) -> dict[str, np.ndarray]:
    """The value of every signal of the circuit of `model`, and of ONE, at lower_stream.SAMPLES
    positions: the last ones of SAMPLE_TEXTS texts, from the end of a text of `length` tokens
    on, where the circuit answers and where its sums are as large. A text is a start token
    and then random tokens that are none, the same ones in every run."""
    circuit = model.circuit
    rng = np.random.default_rng(0)
    others = [token for token in model.codes if token != model.start_token]
    count = lower_stream.SAMPLES // SAMPLE_TEXTS  # the positions of each text
    samples = []
    for _ in range(SAMPLE_TEXTS):
        text = [model.start_token, *rng.choice(others, circuit.length + count - 2).tolist()]
        values = circuit.values([model.codes[token] for token in text])
        samples.append({name: value[-count:] for name, value in values.items()})
    values = {name: np.concatenate([sample[name] for sample in samples]) for name in samples[0]}
    return values | {ONE: np.ones(lower_stream.SAMPLES)}


def lower_across(model: AcrossTransformer, hidden_units=None, repo=beside.GEMMA) -> Lowered:
    """Lower `model` for beside.wide_gemma, as beside.lower_beside lowers a plain transformer:
    with the rows of beside.carried_layout, and the last row at the carry size of the Gemma
    `repo`. The copying heads get the keys of `lookback`, with the bit of the code that
    `start` copies, and the other heads are in `later`. A level feature has the size
    LEVEL_SIZE, until a block empties it."""
    circuit = model.circuit
    rows = beside.carried_layout(model)
    width = len(rows[0])
    reads = lower_stream.lowered_layout(replace(model, layout=list(model.reads.values())))
    reads = [row + [None] * (width - len(row)) for row in reads]  # as wide as the carried rows
    level_names = {*circuit.levels(HEADS), *circuit.tail.inputs}
    sizes = lower_stream.feature_sizes(rows + reads)
    sizes[len(rows) - 1] *= beside.GEMMA_SIZES[repo].carry_size / BIT_SIZE
    for row, row_sizes in zip(rows + reads, sizes):
        row_sizes[[name in level_names for name in row]] = LEVEL_SIZE
    read_by = dict(zip(model.reads, zip(reads, sizes[len(rows) :])))  # a row and its sizes
    values = sample_values(model)
    lower_stream.check_sampled_values(circuit, values)  # refuses a circuit that breaks a rule
    silent = np.array([np.isclose(values[name], 1 / 2) for name in circuit.outputs])
    together = "where one output is 1/2, every output must be 1/2"
    assert (silent.all(axis=0) | ~silent.any(axis=0)).all(), f"{circuit.name}: {together}"
    mean_square = {name: float(np.mean((2 * value - 1) ** 2)) for name, value in values.items()}
    to_lowered = lower_stream.lowered_features(model)
    ones = [f for f, name in enumerate(rows[0]) if name == ONE]
    w_query, w_key = lookback(range(len(model.heads)), ones, width, 1 + circuit.start_bit(), 0)
    attention = lower_stream.lower_attention(model, rows[0], sizes[0])
    attention = replace(attention, w_query=w_query, w_key=w_key)
    blocks, later = [], {}
    residue = list(range(1, 1 + len(circuit.outputs)))  # head 0 erased the code of its token
    for depth, ideal in enumerate(model.blocks, 1):
        before, size_before = rows[depth - 1], sizes[depth - 1]
        if depth in read_by:
            square = lower_stream.stream_square(before, size_before, mean_square)
            read, read_sizes = read_by[depth]
            change = Change([before, read], np.array([size_before, read_sizes]), 1, [])
            lowered = lower_heads(model.later[depth], to_lowered, change, values, mean_square)
            before, size_before = read, read_sizes
            added = lower_stream.stream_square(before, size_before, mean_square) - square
            later[depth] = (lowered, added)
        idle = before == rows[depth]  # between two layers of heads: it erases nothing a second time
        both_sizes = np.array([size_before, sizes[depth]])
        change = Change([before, rows[depth]], both_sizes, 1, [] if idle else residue)
        emptied = [f for f, name in enumerate(before) if name in level_names and not rows[depth][f]]
        change.write_size[emptied] = LEVEL_WRITE_SIZE
        change.size_ratio = change.read_size / change.write_size
        blocks.append(lower_block(ideal, to_lowered, change, mean_square, hidden_units))
        if not idle:
            residue = [f for f in change.released if rows[depth][f] is None]
    embedding = lower_stream.lower_embedding(model, sizes[0])
    no_norm = np.zeros(width)  # beside.py does not use the final norm
    sizes = sizes[: len(rows)]
    return Lowered(model, rows, sizes, mean_square, embedding, attention, blocks, no_norm, later)


def save(model: AcrossTransformer, out_dir, hidden_units: int, check_on=None, repo=beside.GEMMA):
    """Save `model` beside `repo`, a Gemma of beside.GEMMA_SIZES, as one checkpoint in the
    directory `out_dir`: as beside.save does, with its `hidden_units` and its rules. But here
    it is `first` that reads at most as many tokens as a layer has heads, and `lower_across`
    checks the last rule. `check_on`, if given, is a text of `length` tokens or more, so that
    it answers: the weights are checked on it first, at every position and to within
    CHECK_TOLERANCE, or TINY_CHECK_TOLERANCE (see gemma.check_weights)."""
    config = checkpoint.metadata(repo).config
    lowered = lower_across(model, hidden_units, repo)
    wide = beside.wide_gemma(lowered, checkpoint.read_weights(repo), config, repo)
    if check_on is not None:
        starts = [token == model.start_token for token in check_on]
        assert starts[0] and not any(starts[1:]), "check_on must begin with its one start token"
        tolerance = TINY_CHECK_TOLERANCE if repo == beside.TINY_GEMMA else CHECK_TOLERANCE
        gemma.check_weights(wide.weights, wide.config, lowered, check_on, tolerance)
    wide.write(out_dir)
