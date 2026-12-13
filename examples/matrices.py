"""The MLP weights of the models of pictures.py as matrices of 3-bit levels, in PNG files:

- standard_sides.png: the chemistry locker next to Gemma in tiles, in two sides: on the left the
  circuit's features with its hidden units, the first 4096 of a layer, and on the right Gemma's
  features with Gemma's, the last 2048, each twice as high. So the weights across the boundary
  between the circuit and Gemma are left out. In the circuit's own layers, the last 2048 hidden
  units have no weights.
- standard.png: the same model, with every weight on one side.
- before_transforms.png: the model of uniform.py for the same locker, before its transforms.
- transformed.png: that model after them, as uniform.svg draws it, a column for each 2 features.

A matrix is laid out as a picture of picture.py is: a part of a block is the rows of w_gate and
w_value in turn, then w_out above it, the first block at the bottom. But it has a column for each
feature, or for each few (see `matrix`), and rows of a fixed size. In each part, a hidden unit is 2
rows, its row of w_gate and its row of w_value, or its row of w_out twice (on Gemma's side of
standard_sides, each twice): so all parts are equally high, and no row is padding.
A row of the matrix shows the largest magnitude of a run of these rows, as many as the most that
keeps the matrix at least as high as it is wide and divides their number (see `factor`). So a row
may hold the end of one part and the start of the next. Level 0 is zero. Levels 1 to 7 are ranges
of ranks in the whole matrix: of the n different magnitudes other than zero, number k from the
smallest has level ceil(7 k / n), so the largest are 7. A file holds the levels as indices of a
palette of 8 greys, 4 bits a pixel: black for 0, and for level k the grey of picture.py for the top
of its range, k / 7 of the way from picture.DARK to white, so that the circuit's few weights show
on black. `read` gives the levels back, as numpy.asarray(PIL.Image.open(path)) does, and
matrices_svg.py draws each file as an SVG file, a square for each pixel. That file draws a line for
each run of pixels of one grey: almost every pixel of transformed.png is a run of its own, and at a
column a feature its SVG file would be 6.2 MB. With a column for each 2 features, and so half as
many rows, it is 1.6 MB, and every SVG file is 2 MB at most.

Run: uv run --with huggingface_hub examples/matrices.py [out]
This writes the four files to the directory `out` (by default "out"), in 2 minutes with 9 GB of
memory. The first run downloads Gemma's weights, 0.5 GB.
"""

import struct
import sys
import zlib
from pathlib import Path

import chemistry
import numpy as np
import uniform

from reifier import checkpoint, gemma, next_to
from reifier.picture import DARK, block_pixels, gemma_blocks
from reifier.tiles import tiles
from reifier.transformer import transformer

LEVELS = 8  # 3 bits: zero, then 7 ranges of ranks


def factor(rows: int, width: int) -> int:
    """The largest number that divides `rows` and leaves `width` rows at least, or 1."""
    return max(d for d in range(1, max(1, rows // width) + 1) if rows % d == 0)


def matrix(blocks, trained: int = 0, units: int = 0, columns: int = 1) -> np.ndarray:
    """The magnitudes [row, column] of `blocks` (see picture.picture), laid out as the top of
    this file says. Every block has as many hidden units. With `trained` and `units`, the last
    `trained` features and the last `units` hidden units are a trained model's, a side of their
    own; the others must be a whole number of times as many (see next_to.wide_model). A column is
    `columns` features, which must divide those of each side, and shows the largest of them."""
    blocks = list(blocks)
    features, count = blocks[0][0].shape[1], len(blocks[0][0])
    assert all(block[0].shape == (count, features) for block in blocks), "the blocks differ"
    assert (trained == 0) == (units == 0), "a side of a trained model needs features and units"
    ours, mine = features - trained, count - units
    sides = [(slice(0, ours), slice(0, mine)), (slice(ours, features), slice(mine, count))]
    sides = [(part, side) for part, side in sides if part.stop > part.start]
    most = max(side.stop - side.start for _, side in sides)
    assert all(most % (side.stop - side.start) == 0 for _, side in sides), "no whole number"
    assert all((part.stop - part.start) % columns == 0 for part, _ in sides), (
        f"{columns} features a column do not divide those of each side"
    )
    width = features // columns
    high = 2 * most  # rows of a part
    scales = [(1, high // (side.stop - side.start)) for _, side in sides]  # rows of a unit
    shrink = factor(len(blocks) * 2 * high, width)
    found, left = [], np.zeros((0, width))
    for block in blocks:
        native = [
            block_pixels(block, part, side, high, scale, part.stop - part.start)
            for (part, side), scale in zip(sides, scales)
        ]
        pooled = np.hstack(native).reshape(2 * high, width, columns).max(axis=2)
        left = np.vstack([left, pooled])
        whole = len(left) // shrink * shrink
        found.append(left[:whole].reshape(-1, shrink, width).max(axis=1))
        left = left[whole:]
    return np.vstack(found)[::-1]


def levels(magnitudes: np.ndarray) -> np.ndarray:
    """The level of each of `magnitudes`, by rank in all of them (see the top of this file)."""
    distinct = np.unique(magnitudes[magnitudes > 0])
    share = np.searchsorted(distinct, magnitudes, "right") / max(1, len(distinct))
    return np.where(magnitudes > 0, np.ceil((LEVELS - 1) * share), 0).astype(np.uint8)


def palette() -> bytes:
    """The greys of the levels, as PNG lists colours: black, then from DARK to white."""
    greys = [0] + [round(DARK + (255 - DARK) * k / (LEVELS - 1)) for k in range(1, LEVELS)]
    return bytes(grey for grey in greys for _ in range(3))


def png(level: np.ndarray) -> bytes:
    """A PNG file of `level` [row, column], numbers below LEVELS, as indices of the `palette`,
    4 bits a pixel."""
    height, width = level.shape
    even = np.pad(level, ((0, 0), (0, width % 2)))
    packed = even[:, 0::2] << 4 | even[:, 1::2]
    raw = np.hstack([np.zeros((height, 1), np.uint8), packed]).tobytes()  # each row unfiltered

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", width, height, 4, 3, 0, 0, 0)  # 4 bits, a palette
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", head),
            chunk(b"PLTE", palette()),
            chunk(b"IDAT", zlib.compress(raw, 9)),
            chunk(b"IEND", b""),
        ]
    )


def read(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The levels [row, column] of a PNG file that `png` wrote, and the greys of its palette."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    chunks, at = {}, 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        chunks[kind] = chunks.get(kind, b"") + data[at + 8 : at + 8 + length]
        at += 12 + length
    width, height, *form = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert form == [4, 3, 0, 0, 0], "not 4 bits a pixel of a palette, as `png` writes"
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(height, -1)
    assert not raw[:, 0].any(), "a row is filtered, which `png` does not do"
    level = np.stack([raw[:, 1:] >> 4, raw[:, 1:] & 15], axis=2).reshape(height, -1)
    return level[:, :width], np.frombuffer(chunks[b"PLTE"], np.uint8)[::3].copy()


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, blocks, trained: int = 0, units: int = 0, columns: int = 1):
        level = levels(matrix(blocks, trained, units, columns))
        (out / f"{name}.png").write_bytes(png(level))
        print(f"{name}.png: {level.shape[0]} rows, {level.shape[1]} columns")

    lock = chemistry.CHEMISTRY
    config = checkpoint.metadata(lock.repo).config
    trained = config["hidden_size"]  # Gemma's features: the last of the stream
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    sample = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    wide = next_to.wide_model(tiled, checkpoint.read_weights(lock.repo), config, sample)
    blocks = list(gemma_blocks(wide.weights, wide.config))
    save("standard_sides", blocks, trained, config["intermediate_size"])
    save("standard", blocks)
    del wide, blocks
    wide, own = uniform.beside_model(lock)
    save("before_transforms", gemma_blocks(wide.weights, wide.config))
    uniform.uniform(wide, own, trained, np.random.default_rng(uniform.SEED))
    save("transformed", gemma_blocks(wide.weights, wide.config), columns=2)  # an SVG under 2 MB
    print(f"Saved them in {out}.")
