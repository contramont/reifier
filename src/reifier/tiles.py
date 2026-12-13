"""Step 15, tiles: a layout in which each part of a circuit is a rectangle of the weights.

A tile is what one subcircuit computes in one block: the MLPs of one depth that follow each other
in the circuit and have the same name up to the last "/" (see circuit.py). Their hidden units are
next to each other in the block (see transformer.block). `tiles` puts their outputs next to each
other in the stream too. So in w_out a tile is a rectangle, its hidden units by its features, and
in w_gate and w_value it is one for each tile that it reads. Only an output of the circuit is
elsewhere: in its bit of the code. examples/pictures.py shows the tiles, and `named_tiles` says
where each one is. Lowered with copies of its hidden units (see lower.repeat_units), a tile is one
rectangle for each copy. A tile that is on both sides of the ONE features that the lowering
adds, right after the code (see lower_stream.lowered_layout), is parted there.

Features are used again, as in layout.py: a tile takes the first empty features next to each other
that are enough for its outputs. If there are none, it takes the first that are empty or that its
layer releases, and overwrites those. Only then does it make the stream wider. A signal stays in
its feature until the last layer that reads it, so the signals of a tile can be released in
different layers: a later tile takes the features that are empty by then, if it fits in them.
"""

import re
from itertools import groupby, takewhile
from math import inf

from .circuit import Circuit
from .layout import ONE, Layout, depths, release_depths
from .transformer import Transformer


def subcircuit_of(name: str) -> str:
    """The name of the subcircuit that made an MLP: the name of the MLP up to the last "/". It
    is empty for an MLP of no subcircuit."""
    return name.rpartition("/")[0]


def first_run(free: set[int], width: int, count: int) -> int:
    """Where the first `count` features that are next to each other and all in `free` start, in
    a stream of `width` features. If there are none, they start with the features of `free` at
    the end of the stream, and the rest are new."""
    start = 0
    for feature in range(width):
        if feature not in free:
            start = feature + 1
        elif feature + 1 - start == count:
            break
    return start


def tiles(circuit: Circuit, first_row: list[str | None], reserved: dict[str, int]) -> Layout:
    """A layout of `circuit` to use in place of layout.layout, which takes the same arguments:
    transformer(circuit, codes, tiles). As there, a tile takes the feature of a reserved signal
    only if its own signals are all released before the layer that makes that signal, and a
    signal that need not be a bit takes no part in overwriting."""
    depth_of = depths(circuit)
    assert ONE not in depth_of, f"{circuit.name}: no signal may be named {ONE}"
    released_at = release_depths(circuit, depth_of)
    non_bits = circuit.non_bits()
    free_until = {f: depth_of[name] - 1 for name, f in reserved.items()}  # see layout.layout
    rows = [list(first_row)]
    for depth in range(1, max(depth_of.values()) + 1):
        before = rows[-1]
        row = [None if released_at.get(name) == depth else name for name in before]
        empty = {f for f, name in enumerate(before) if name is None}
        released = {f for f, name in enumerate(before) if name and row[f] is None}
        overwritable = {f for f in released if before[f] not in non_bits}
        made = [m for m in circuit.mlps if depth_of[m.outputs[0]] == depth]
        for _, tile in groupby(made, lambda m: subcircuit_of(m.name)):
            outputs = [name for m in tile for name in m.outputs]
            new = [name for name in outputs if name not in reserved]
            last = max([released_at[name] for name in new], default=0)  # the tile is gone by then
            lent = {f for f in empty | overwritable if last <= free_until.get(f, inf)}
            start = first_run(empty & lent, len(row), len(new))
            if start + len(new) > len(row) and not non_bits.intersection(new):
                start = first_run(lent, len(row), len(new))
            taken = range(start, start + len(new))
            row += [None] * (taken.stop - len(row))
            feature_of = reserved | dict(zip(new, taken))
            for name in outputs:
                row[feature_of[name]] = name
            empty.difference_update(taken)
            overwritable.difference_update(taken)
        rows.append(row)
    return [row + [None] * (len(rows[-1]) - len(row)) for row in rows]


def named_tiles(model: Transformer) -> list[list[tuple[str, range, list[int]]]]:
    """The tiles of each block of `model`, a transformer of either layout: for each tile, its
    name, its hidden units and the features of its outputs. The name is what the names of its
    MLPs share, in whole words and numbers, up to the first character that is not of a name:
    round12/theta. It is empty for MLPs of the top level whose names share nothing."""
    outputs = {m.name: m.outputs for m in model.circuit.mlps}
    found = []
    for block, row in zip(model.blocks, model.layout[1:]):
        found.append([])
        # An eraser and the constant unit are of no MLP: they come last, and are left out.
        units = [unit for unit in enumerate(block.mlp_names) if unit[1] is not None]
        for _, run in groupby(units, lambda unit: subcircuit_of(unit[1])):
            numbers, names = zip(*run)
            parts = [re.findall(r"[^\W\d]+|\d+|.", mlp) for mlp in names]  # words, numbers, marks
            shared = takewhile(lambda same: len(set(same)) == 1, zip(*parts))
            name = re.match(r"[\w/.]*", "".join(same[0] for same in shared))[0].rstrip("/.")
            features = [
                row.index(output) for mlp in dict.fromkeys(names) for output in outputs[mlp]
            ]
            found[-1].append((name, range(numbers[0], numbers[-1] + 1), features))
    return found
