"""Step 16, pictures: the weights of the MLP blocks of a model as one grey image, in vectors.

Every pixel shows weights: the picture has no axes and no text. A block is two parts, equally
large. The lower part is w_gate and w_value as one matrix, with their rows in turn: the row of
w_gate of a hidden unit, then its row of w_value just above. So the two rows that a hidden unit
multiplies (see transformer.py) are next to each other, and where a picture has fewer rows of
pixels than that, they are in one. The upper part is w_out, on its side. So both parts have the
features from left to right and the hidden units from bottom to top, and a hidden unit is as high
up in one as in the other. The first block is at the bottom, so the stream flows upward, and all
blocks are equally high. With tiles.py, each part of a circuit is a rectangle of its own, and
tiles.named_tiles says which.

A circuit beside a trained model (see beside.py, next_to.py) has the first features of the stream,
and the model the last. The picture then has two sides. The left side is the circuit's features,
with the hidden units that read or write them, and the right side the model's, with theirs: each
as wide as its share of the features. So every weight is on one side, and every trained weight is
to the right of every weight of the circuit. Where a layer has no hidden units for a side, that
side is black.

The weights of the norms are folded in (see `gemma_blocks`). A row of w_out whose post-norm weight
is 0, such as a dropped row (see lower.py), is then zeros: it is black. A pixel shows the largest
magnitude of the weights that it covers. A grey is a rank, not a magnitude. Zero is black. Any
other magnitude is between DARK and white. Of the n different magnitudes of its side, sorted, the
smallest first, number k is k / n of the way from DARK to white. So the different magnitudes are
evenly apart in grey, however far apart the weights are: were the largest magnitude infinite, it
would be white, and no other grey would change. A weight that is not a number is drawn as an
infinite one. A grey of one side says nothing about the other.

The SVG file draws the pixels as squares, as a path of lines for each grey (see `svg`): it holds
no raster image, so it stays sharp at any size.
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


def block_pixels(block, features: slice, height: int, width: int) -> np.ndarray:
    """The pixels [2 * height, width] of `block` on `features`, upside down: the rows of w_gate
    and w_value in turn, then w_out, of the hidden units that have a weight there. Without such
    units, it is zeros."""
    w_gate, w_value, w_out = block[0][:, features], block[1][:, features], block[2].T[:, features]
    units = w_gate.any(axis=1) | w_value.any(axis=1) | w_out.any(axis=1)
    if not units.any():
        return np.zeros((2 * height, width))
    in_turn = np.stack([w_gate[units], w_value[units]], axis=1).reshape(-1, w_gate.shape[1])
    return np.vstack([pool(in_turn, height, width), pool(w_out[units], height, width)])


def shade(pixels: np.ndarray) -> np.ndarray:
    """The greys of `pixels`, from 0 to 255, by rank (see the top of this file)."""
    magnitudes = np.unique(pixels[pixels > 0])
    share = np.searchsorted(magnitudes, pixels, "right") / max(1, len(magnitudes))
    return np.ceil(np.where(pixels > 0, DARK + (255 - DARK) * share, 0)).astype(np.uint8)


def sheet(blocks, trained: int, width: int, height: int) -> np.ndarray:
    """The greys of the picture of `blocks` (see `picture`). Each side is made upside down, and
    the sheet is then turned over."""
    blocks = list(blocks)
    assert blocks, "no block: `blocks` is empty, or a generator that was used before"
    features = blocks[0][0].shape[1]
    assert all(block[0].shape[1] == features for block in blocks), "the blocks differ in features"
    assert 0 <= trained <= features, f"`trained` is {trained}: the stream has {features} features"
    ours = features - trained  # the features of the circuit: the first of the stream
    right = -(-width * trained // features)  # the pixels across the model's side: 1 at least
    high = max(1, height // (2 * len(blocks)))  # the pixels up w_out: a block is twice it
    greys = []
    for part, wide in ((slice(0, ours), width - right), (slice(ours, features), right)):
        pixels = [block_pixels(block, part, high, wide) for block in blocks]
        greys.append(shade(np.vstack(pixels)))
    return np.hstack(greys)[::-1]


def svg(grey: np.ndarray) -> str:
    """The text of an SVG file of `grey`, the greys [height, width] of an image, as uint8: a black
    rectangle, and a path for each other grey, with a line across each run of pixels of that grey in
    a row. A line is 1 wide and along the middle of its pixels, so that it covers them, and only
    them. Antialiasing is off, so that no seam shows between two pixels at any size."""
    height, width = grey.shape
    flat = grey.ravel()
    begins = np.ones(flat.size, bool)
    begins[1:] = flat[1:] != flat[:-1]
    begins[::width] = True  # a run ends with its row
    starts = np.flatnonzero(begins)
    lengths = np.diff(starts, append=flat.size)
    lit = flat[starts] > 0  # the runs of black are the ground
    starts, lengths, values = starts[lit], lengths[lit], flat[starts[lit]]
    paths = []
    for value in np.unique(values):
        y, x = np.divmod(starts[values == value], width)
        n = lengths[values == value]
        moves = zip(x[1:] - x[:-1] - n[:-1], np.diff(y), n[1:])  # from the end of the run before
        d = f"M{x[0]} {y[0]}h{n[0]}" + "".join(f"m{a} {b}h{c}" for a, b, c in moves)
        paths.append(f'<path stroke="#{value:02x}{value:02x}{value:02x}" d="{d}"/>')
    size = f'width="{width}" height="{height}"'
    root = f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="0 0 {width} {height}"'
    lines = '<g fill="none" transform="translate(0 .5)">'  # y + 0.5: the middle of row y
    head = [f'{root} shape-rendering="crispEdges">', f"<rect {size}/>", lines]
    return "\n".join([*head, *paths, "</g>", "</svg>\n"])


def picture(blocks, trained: int = 0, width: int = 384, height: int = 768) -> str:
    """The text of an SVG file with the picture of `blocks`, the first block first. A block is
    (w_gate, w_value, w_out): one of `gemma_blocks`, or (b.w_gate, b.w_value, b.w_out) for a
    block b of an ideal transformer. The last `trained` features are those of a trained model:
    Gemma has config["hidden_size"] of them. The picture is `width` pixels wide and about
    `height` high: the height is rounded down so that every block gets the same number of rows,
    and a block gets two rows at least."""
    return svg(sheet(blocks, trained, width, height))
