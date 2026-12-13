"""Pictures of MLP weights: the chemistry locker of chemistry.py next to Gemma 3 270M, and the model
of uniform.py for it, which computes the same but looks like noise. README.md shows two of them.

A picture shows the MLP blocks of a model, the first at the bottom, with their norms folded in
(see transforms.folded_mlps). Its columns are the features of the stream, Gemma's on the right,
and a block is two parts as high as each other: the rows of w_gate and w_value of each hidden unit
in turn, then the row of w_out of each, twice, so that a hidden unit is as high in both. These
are the native rows. A pixel shows the largest magnitude of the weights that it covers: a column
is 1 feature or a few, and a row a run of native rows, as long as the longest run that divides
their number and leaves the picture at least as high as it is wide (see `factor`), so it may hold
the end of one part and the start of the next. Every pixel is a square. Level 0 is zero; levels 1
to 7 are ranges of ranks in the whole picture: of its n different magnitudes other than zero,
number k from the smallest has level ceil(7 k / n). Level 0 is black and level k the grey k / 7 of
the way from DARK to white, so that the few weights of a circuit show on black.

- standard_sides: the chemistry locker next to Gemma in tiles (see next_to.py), in two sides. On
  the left are the circuit's features and its hidden units, the first 4096 of each layer, and on
  the right Gemma's features and its 2048 units, each twice as high, so the weights across the
  boundary, all zeros, are left out. In the circuit's own layers, the last 2048 units are empty.
- standard: the same model, with every weight on one side.
- before_transforms: the model of uniform.py for the same locker, its own 16 layers, Gemma's 18
  and one more, before its transforms.
- transformed: that model after them, a column for each 2 features. An SVG file draws a line for
  each run of pixels of one grey, and almost every pixel here is a run of its own: at a column a
  feature, transformed.svg would be 6.2 MB rather than 1.6 MB.

Each picture is a PNG file of its levels, 4 bits a pixel, and an SVG file of its pixels as vectors
(see `svg`), 0.7 to 2 MB, as assets/pictures holds them. README.md shows standard_sides.svg and
transformed.svg.

Run: uv run --with huggingface_hub examples/pictures.py [out]
This writes the eight files to `out` (by default "out"), in a minute with 8 GB of memory. The
first run downloads Gemma's weights, 0.5 GB.
"""

import functools
import struct
import sys
import zlib
from pathlib import Path

import chemistry
import numpy as np
import uniform
from transforms import folded_mlps

from reifier import checkpoint, gemma, next_to
from reifier.tiles import tiles
from reifier.transformer import transformer

DARK = 96  # the grey just below level 1: easy to tell from black
GREYS = np.array([0, *(round(DARK + (255 - DARK) * k / 7) for k in range(1, 8))], np.uint8)


def factor(rows: int, width: int) -> int:
    """The largest number that divides `rows` and leaves `width` rows at least, or 1."""
    return max(d for d in range(1, max(1, rows // width) + 1) if rows % d == 0)


def native(block, sides, columns: int) -> np.ndarray:
    """The magnitudes of the native rows of `block`, a side next to the other: a side is (its
    features, its hidden units, how many native rows each of their rows is). A column is the
    largest of `columns` features."""
    w_gate, w_value, w_out = block
    found = []
    for features, units, stretch in sides:
        gate, value = w_gate[units, features], w_value[units, features]
        out = np.ascontiguousarray(w_out[features, units].T)  # as a view, 15 times slower to stack
        rows = np.concatenate([np.stack([gate, value], 1), np.stack([out, out], 1)])
        rows = np.abs(rows.reshape(-1, gate.shape[1]))
        rows = functools.reduce(np.maximum, [rows[:, k::columns] for k in range(columns)])
        found.append(rows.repeat(stretch, axis=0))
    return np.hstack(found)


def matrix(blocks, trained: int = 0, units: int = 0, columns: int = 1) -> np.ndarray:
    """The magnitudes [row, column] of the picture of `blocks`, each (w_gate, w_value, w_out) with
    as many hidden units as the others, the first block at the bottom. With `trained` and `units`,
    the last `trained` features and the last `units` hidden units are a trained model's, a side of
    their own, and the circuit's units a whole number of times as many (see next_to.wide_model).
    A column is `columns` features, which must divide those of each side."""
    blocks = list(blocks)
    count, features = blocks[0][0].shape
    assert all(block[0].shape == (count, features) for block in blocks), "the blocks differ"
    assert (trained == 0) == (units == 0), "a side of a trained model needs features and units"
    cut, split = features - trained, count - units
    sides = [(slice(0, cut), slice(0, split)), (slice(cut, features), slice(split, count))]
    sides = [(part, side) for part, side in sides if part.start < part.stop]
    most = max(side.stop - side.start for _, side in sides)
    assert all(most % (side.stop - side.start) == 0 for _, side in sides), "no whole number"
    assert all((part.stop - part.start) % columns == 0 for part, _ in sides), (
        f"{columns} features a column do not divide those of each side"
    )
    sides = [(part, side, most // (side.stop - side.start)) for part, side in sides]
    high, width = 4 * most, features // columns  # the native rows of a block, and the columns
    shrink = factor(len(blocks) * high, width)
    pixels = np.zeros((len(blocks) * high // shrink, width), np.float32)
    for at, block in enumerate(blocks):
        row = (at * high + np.arange(high)) // shrink  # the row of the picture of each native row
        starts = np.flatnonzero(np.diff(row, prepend=-1))
        largest = np.maximum.reduceat(native(block, sides, columns), starts)
        pixels[row[starts]] = np.maximum(pixels[row[starts]], largest)
    return pixels[::-1]


def levels(magnitudes: np.ndarray) -> np.ndarray:
    """The level of each of `magnitudes`, by rank in all of them (see the top of this file)."""
    distinct = np.unique(magnitudes[magnitudes > 0])
    share = np.searchsorted(distinct, magnitudes, "right") / max(1, len(distinct))
    return np.where(magnitudes > 0, np.ceil(7 * share), 0).astype(np.uint8)


def png(level: np.ndarray) -> bytes:
    """A PNG file of `level` [row, column], 4 bits a pixel, as indices of a palette of GREYS."""
    height, width = level.shape
    even = np.pad(level, ((0, 0), (0, width % 2)))
    raw = np.hstack([np.zeros((height, 1), np.uint8), even[:, 0::2] << 4 | even[:, 1::2]])

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", width, height, 4, 3, 0, 0, 0)  # 4 bits, a palette
    chunks = [(b"IHDR", head), (b"PLTE", GREYS.repeat(3).tobytes())]
    chunks += [(b"IDAT", zlib.compress(raw.tobytes(), 9)), (b"IEND", b"")]  # rows unfiltered
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunk(kind, data) for kind, data in chunks)


def runs(mask: np.ndarray) -> tuple:
    """The rows, starts and ends of the runs of True along the rows of `mask`, row by row."""
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    return rows, starts, np.nonzero(edges == -1)[1]


def stacks(mask: np.ndarray) -> tuple:
    """The tops, starts, ends and heights of the stacks of `mask`, row by row: a stack is a run
    of True in a row, and the same run in each row below it that has one."""
    rows, starts, ends = runs(mask)
    order = np.lexsort((rows, ends, starts))  # the runs of each span, from the top down
    rows, starts, ends = rows[order], starts[order], ends[order]
    new = np.ones(len(rows), bool)
    new[1:] = (starts[1:] != starts[:-1]) | (ends[1:] != ends[:-1]) | (rows[1:] != rows[:-1] + 1)
    first = np.flatnonzero(new)
    tops, starts, ends = rows[first], starts[first], ends[first]
    order = np.lexsort((starts, tops))
    return tops[order], starts[order], ends[order], np.diff(first, append=len(rows))[order]


def svg(grey: np.ndarray) -> str:
    """The text of an SVG file of `grey`, the greys [row, column] of a picture, as uint8, a square
    of 1 by 1 for each pixel. On black, a path for each other grey has a line across each stack of
    runs of pixels of that grey: as thick as the stack and along its middle, so that it covers its
    pixels, and only them. A screen pixel that two lines cover in part blends them over what is
    under them, so under the lines is a ground: for each stack of runs of pixels that are not
    black, a path in their mean grey that covers them and, under the next row's own, the pixels
    below them that are not black either. Else, at most sizes, the black would show between the
    lines as seams. A stack of one grey over black needs no ground."""
    height, width = grey.shape
    lit = grey > 0
    colour = "#{0:02x}{0:02x}{0:02x}".format
    ground = []
    for top, a, b, high in zip(*stacks(lit)):
        block, below = grey[top : top + high, a:b], lit[top + high : top + high + 1, a:b]
        if block.min() < block.max() or below.any():
            _, starts, ends = runs(below)
            more = "".join(
                f"M{a + c} {top + high}h{e - c}v1h{c - e}z" for c, e in zip(starts, ends)
            )
            d = f"M{a} {top}h{b - a}v{high}h{a - b}z{more}"
            ground.append(f'<path fill="{colour(round(block.mean()))}" d="{d}"/>')
    lines = []
    for value in np.unique(grey[lit]):
        tops, starts, ends, highs = stacks(grey == value)
        for high in np.unique(highs):
            y, x, end = tops[highs == high], starts[highs == high], ends[highs == high]
            moves = zip(x[1:] - end[:-1], np.diff(y), (end - x)[1:])  # from the end of the last
            d = f"M{x[0]} {y[0]}h{end[0] - x[0]}" + "".join(f"m{a} {b}h{c}" for a, b, c in moves)
            thick = f' stroke-width="{high}"' if high > 1 else ""
            middle = f'transform="translate(0 {high / 2:g})"'  # of the rows from y to y + high
            lines.append(f'<path stroke="{colour(value)}"{thick} {middle} d="{d}"/>')
    size = f'width="{width}" height="{height}"'
    head = f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="0 0 {width} {height}">'
    return "\n".join(
        [head, f"<rect {size}/>", *ground, '<g fill="none">', *lines, "</g>", "</svg>\n"]
    )


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, blocks, trained: int = 0, units: int = 0, columns: int = 1):
        level = levels(matrix(blocks, trained, units, columns))
        (out / f"{name}.png").write_bytes(png(level))
        drawn = svg(GREYS[level])
        (out / f"{name}.svg").write_text(drawn)
        print(f"{name}: {level.shape[1]} by {level.shape[0]}, {len(drawn) / 1e6:.1f} MB as SVG")

    lock = chemistry.CHEMISTRY
    config = checkpoint.metadata(lock.repo).config
    trained = config["hidden_size"]  # Gemma's features: the last of the stream
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    sample = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    wide = next_to.wide_model(tiled, checkpoint.read_weights(lock.repo), config, sample)
    standard = list(folded_mlps(wide.weights, wide.config))
    save("standard_sides", standard, trained, config["intermediate_size"])
    save("standard", standard)
    del wide, standard
    wide, own = uniform.beside_model(lock)
    save("before_transforms", folded_mlps(wide.weights, wide.config))
    uniform.uniform(wide, own, trained, np.random.default_rng(uniform.SEED))
    save("transformed", folded_mlps(wide.weights, wide.config), columns=2)
    print(f"Saved them in {out}.")
