"""Step 16, pictures: the weights of the MLP blocks of a model as one grey image, in vectors.

Every pixel shows weights: the picture has no axes and no text. A block is two parts, equally
large. The lower part is w_gate and w_value as one matrix, with their rows in turn: the row of
w_gate of a hidden unit, then its row of w_value just above. So the two rows that a hidden unit
multiplies (see transformer.py) are next to each other, and where a picture has fewer rows of
pixels than that, they are in one. The upper part is w_out, on its side. So both parts have the
features from left to right and the hidden units from bottom to top, and a hidden unit is as high
up in one as in the other. The first block is at the bottom, so the stream flows upward, and all
blocks are equally high. So is a hidden unit: a row of pixels is a whole number of hidden units,
or a hidden unit an even number of rows, the same in every block, as many as the block with the
most hidden units needs to fit (see `unit_rows`). A block with fewer leaves the rows above its
last hidden unit black. With tiles.py, each part of a circuit is a rectangle of its own, and
tiles.named_tiles says which.

A circuit beside a trained model (see beside.py, next_to.py) has the first features of the stream,
and the model the last. The picture then has two sides, each as wide as its share of the features.
The left side is the circuit's features, with the hidden units that read or write them and those
that have no weight at all, and the right side the model's, with the hidden units that read or
write them. Each side fits its own hidden units, as above. So every weight that is not zero is on
one side, and every trained weight is to the right of every weight of the circuit. The zeros left
out are those of a hidden unit on the other side only: the weights across the boundary between
the circuit and the model, which a model of next_to.py does not have. Where a layer has no hidden
units for a side, that side is black. The model's side may have larger pixels than the circuit's
(see `sheet`): its weights look alike at any size, and they cost a file the most, as almost each
of its pixels has a grey of its own.

The weights of the norms are folded in (see `gemma_blocks`). A row of w_out whose post-norm weight
is 0, such as a dropped row (see lower.py), is then zeros: it is black. A pixel shows the largest
magnitude of the weights that it covers. A grey is a rank, not a magnitude. Zero is black. Any
other magnitude is between DARK and white. Of the n different magnitudes of its side, sorted, the
smallest first, number k is k / n of the way from DARK to white. So the different magnitudes are
evenly apart in grey, however far apart the weights are: were the largest magnitude infinite, it
would be white, and no other grey would change. A weight that is not a number is drawn as an
infinite one. A grey of one side says nothing about the other.

The SVG file draws the pixels as squares, as a path of lines for each grey, over a ground that
keeps seams from showing between them (see `svg`). It holds no raster image, so it stays sharp at
any size.
"""

import numpy as np

from .gemma import norm_offset

DARK = 96  # the smallest magnitude is just lighter than this grey: easy to tell from black


def gemma_blocks(weights, config: dict):
    """The MLP block of each layer of the Gemma of `weights` and `config` (see gemma.run), as
    (w_gate, w_value, w_out) with its norms folded in: a pre-norm weight multiplies the column of
    its feature in w_gate and w_value, and a post-norm weight its row of w_out. What is left of
    a norm is a division by an RMS. A layer whose MLP tensors `weights` lacks is left out."""
    for layer in range(len(config["layer_types"])):
        name = f"layers.{layer}."
        if name + "mlp.gate_proj.weight" in weights:
            pre_norm = norm_offset(config) + weights[name + "pre_feedforward_layernorm.weight"]
            post_norm = norm_offset(config) + weights[name + "post_feedforward_layernorm.weight"]
            w_gate = weights[name + "mlp.gate_proj.weight"] * pre_norm
            w_value = weights[name + "mlp.up_proj.weight"] * pre_norm
            yield w_gate, w_value, weights[name + "mlp.down_proj.weight"] * post_norm[:, None]


def pool(matrix: np.ndarray, height: int, width: int) -> np.ndarray:
    """`matrix` as pixels [height, width]: a pixel is the largest magnitude of the entries that
    it covers, as many as any other covers (a neighbor may share one), or of the entry it is in."""
    spans = tuple(-(-np.array(matrix.shape) // (height, width)))  # ceil(n / pixels) entries each
    starts = np.ix_(*(np.arange(p) * n // p for n, p in zip(matrix.shape, (height, width))))
    pixels = np.lib.stride_tricks.sliding_window_view(np.abs(matrix), spans)[starts].max((2, 3))
    return np.nan_to_num(pixels, nan=np.inf, posinf=np.inf)  # max keeps a NaN: it is infinite


def unit_rows(units: int, rows: int) -> tuple[int, int]:
    """How `units` hidden units fit in `rows` rows of pixels, as (n, high): n hidden units to a
    row, or each hidden unit `high` rows high. One of the two is 1, and `high` is even, so that
    the row of w_gate of a hidden unit is as high as its row of w_value."""
    units = max(1, units)
    if 2 * units <= rows:
        return 1, rows // (2 * units) * 2
    return -(-units // rows), 1


def unit_pixels(matrix: np.ndarray, per_unit: int, scale: tuple, rows: int) -> np.ndarray:
    """The magnitudes of `matrix`, `per_unit` rows to a hidden unit, in `rows` rows at `scale`
    (see `unit_rows`): a row of pixels shows the largest that it covers, and the rows after the
    last hidden unit are zeros."""
    n, high = scale
    group, repeat = (n * per_unit, 1) if high == 1 else (1, high // per_unit)  # rows to rows
    whole = np.zeros((-(-len(matrix) // group) * group, matrix.shape[1]))
    whole[: len(matrix)] = np.abs(matrix)  # NaN stays NaN: `pool` makes it infinite
    pixels = whole.reshape(-1, group, matrix.shape[1]).max(axis=1).repeat(repeat, axis=0)
    assert len(pixels) <= rows, f"{len(matrix) // per_unit} hidden units do not fit in {rows} rows"
    return np.vstack([pixels, np.zeros((rows - len(pixels), matrix.shape[1]))])


def block_pixels(block, features: slice, units, rows: int, scale: tuple, width: int):
    """The pixels [2 * rows, width] of `block` on `features`, upside down, of the hidden units
    `units` (a mask, or indices) at `scale` (see `unit_rows`): the rows of w_gate and w_value
    in turn, then w_out."""
    w_gate, w_value, w_out = (
        matrix[units][:, features] for matrix in (block[0], block[1], block[2].T)
    )
    if not w_out.size:
        return np.zeros((2 * rows, width))
    in_turn = np.stack([w_gate, w_value], axis=1).reshape(-1, w_gate.shape[1])
    parts = [unit_pixels(in_turn, 2, scale, rows), unit_pixels(w_out, 1, scale, rows)]
    return pool(np.vstack(parts), 2 * rows, width)


def weighs_on(block, features: slice) -> np.ndarray:
    """Whether each hidden unit of `block` has a weight on `features`, in any of its matrices."""
    w_gate, w_value, w_out = block[0][:, features], block[1][:, features], block[2][features]
    return w_gate.any(axis=1) | w_value.any(axis=1) | w_out.any(axis=0)


def shade(pixels: np.ndarray) -> np.ndarray:
    """The greys of `pixels`, from 0 to 255, by rank (see the top of this file)."""
    magnitudes = np.unique(pixels[pixels > 0])
    share = np.searchsorted(magnitudes, pixels, "right") / max(1, len(magnitudes))
    return np.ceil(np.where(pixels > 0, DARK + (255 - DARK) * share, 0)).astype(np.uint8)


def sheet(blocks, trained: int, width: int, height: int, coarse: int = 1) -> np.ndarray:
    """The greys of the picture of `blocks` (see `picture`). Each side is made upside down, and
    the sheet is then turned over. A pixel of the model's side is `coarse` pixels of the sheet
    across and up, so its side is a whole number of its pixels across, and a block of them up."""
    blocks = list(blocks)
    assert blocks, "no block: `blocks` is empty, or a generator that was used before"
    features = blocks[0][0].shape[1]
    assert all(block[0].shape[1] == features for block in blocks), "the blocks differ in features"
    assert 0 <= trained <= features, f"`trained` is {trained}: the stream has {features} features"
    ours = features - trained  # the features of the circuit: the first of the stream
    right = -(-width * trained // features // coarse) * coarse  # the model's side: 1 pixel at least
    high = max(1, height // (2 * len(blocks)) // coarse) * coarse  # up w_out: a block is twice it
    theirs = [weighs_on(block, slice(ours, features)) for block in blocks]
    mine = [weighs_on(block, slice(0, ours)) | ~model for block, model in zip(blocks, theirs)]
    greys = []
    for part, units, wide, size in (
        (slice(0, ours), mine, width - right, 1),
        (slice(ours, features), theirs, right, coarse),
    ):
        scale = unit_rows(max(int(each.sum()) for each in units), high // size)
        pixels = [
            block_pixels(block, part, each, high // size, scale, wide // size)
            for block, each in zip(blocks, units)
        ]
        greys.append(shade(np.vstack(pixels)).repeat(size, axis=0).repeat(size, axis=1))
    return np.hstack(greys)[::-1]


def runs(mask: np.ndarray) -> tuple:
    """The rows, starts and ends of the runs of True along the rows of `mask`, row by row."""
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    return rows, starts, np.nonzero(edges == -1)[1]


def colour(grey) -> str:
    """The colour of a grey from 0 to 255, as SVG writes it."""
    return "#" + 3 * f"{grey:02x}"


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


def svg(grey: np.ndarray, scale: tuple = (1, 1)) -> str:
    """The text of an SVG file of `grey`, the greys [height, width] of an image, as uint8. On black,
    a path for each other grey has a line across each stack of runs of pixels of that grey (see
    `stacks`): as thick as the stack and along its middle, so that it covers its pixels, and only
    them. A screen pixel that two lines cover in part blends them over what is under them, so under
    the lines is a ground: for each stack of runs of pixels that are not black, a path in their mean
    grey that covers them and, under the next row's own, the pixels below them that are not black
    either. Else, at most sizes, the black would show between the lines as seams. A stack of one
    grey over black needs no ground. The file has nothing but paths, and one black rectangle. A
    pixel is drawn `scale` (rows, columns) units high and wide: so the file can keep the shape of
    an image that `grey` stands for, a pixel for each rows by columns of it."""
    height, width = grey.shape
    lit = grey > 0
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
            moves = zip(
                x[1:] - end[:-1], np.diff(y), (end - x)[1:]
            )  # from the end of the line before
            d = f"M{x[0]} {y[0]}h{end[0] - x[0]}" + "".join(f"m{a} {b}h{c}" for a, b, c in moves)
            thick = f' stroke-width="{high}"' if high > 1 else ""
            middle = f'transform="translate(0 {high / 2:g})"'  # of the rows from y to y + high
            lines.append(f'<path stroke="{colour(value)}"{thick} {middle} d="{d}"/>')
    size = f'width="{width}" height="{height}"'
    shown = f'width="{width * scale[1]}" height="{height * scale[0]}"'
    stretch = ' preserveAspectRatio="none"' if scale[0] != scale[1] else ""
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" {shown} viewBox="0 0 {width} {height}"{stretch}>'
    )
    return "\n".join(
        [head, f"<rect {size}/>", *ground, '<g fill="none">', *lines, "</g>", "</svg>\n"]
    )


def picture(blocks, trained: int = 0, width: int = 384, height: int = 768, coarse: int = 1) -> str:
    """The text of an SVG file with the picture of `blocks`, the first block first. A block is
    (w_gate, w_value, w_out): one of `gemma_blocks`, or (b.w_gate, b.w_value, b.w_out) for a
    block b of an ideal transformer. The last `trained` features are those of a trained model:
    Gemma has config["hidden_size"] of them. The picture is `width` pixels wide and about
    `height` high: the height is rounded down so that every block gets the same number of rows,
    and a block gets two rows at least. A pixel of the model's side is `coarse` of them across and
    up (see `sheet`)."""
    return svg(sheet(blocks, trained, width, height, coarse))
