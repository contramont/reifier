"""The MLP weights of the models of pictures.py as matrices of 3-bit levels, in PNG files:

- standard_sides.png: the chemistry locker next to Gemma in tiles, in two sides, as chemistry.svg
  draws it: the weights across the boundary between the circuit and Gemma are left out.
- standard.png: the same model, with every weight on one side.
- before_transforms.png: the model of uniform.py for the same locker, before its transforms.
- transformed.png: that model after them, as uniform.svg draws it.

A matrix is laid out as a picture of picture.py is: a part of a block is the rows of w_gate and
w_value in turn, then w_out above it, the first block at the bottom. But it has a column for each
feature, and a fixed scale up: in each part, a hidden unit is 2 rows, its row of w_gate and its row
of w_value, or its row of w_out twice, and a row of the matrix shows the largest magnitude of SHRINK
of them (see picture.pool). So all parts are equally high, as high as the one with the most hidden
units needs: a part with fewer, or a side with fewer, as Gemma's in standard_sides.png, is 0 above
its last hidden unit. Level 0 is zero. Levels 1 to 7 are ranks in the whole matrix: of the n
different magnitudes other than zero, number k from the smallest has level ceil(7 k / n), so the
largest has 7. A file holds the levels as indices of a palette of 8 greys, from black to white,
4 bits a pixel: numpy.asarray(PIL.Image.open(path)) gives them back.

Run: uv run --with huggingface_hub examples/matrices.py [out]
This writes the four files to the directory `out` (by default "out"), in 2 minutes with 9 GB
of memory. The first run downloads Gemma's weights, 0.5 GB.
"""

import struct
import sys
import zlib
from pathlib import Path

import chemistry
import numpy as np
import uniform

from reifier import checkpoint, gemma, next_to
from reifier.picture import block_pixels, gemma_blocks, pool, weighs_on
from reifier.tiles import tiles
from reifier.transformer import transformer

SHRINK = 35  # rows of a part of a block, 2 to a hidden unit, to a row of a matrix
LEVELS = 8  # 3 bits: zero, then 7 ranks


def matrix(blocks, trained: int = 0) -> np.ndarray:
    """The magnitudes [row, feature] of `blocks` (see picture.picture), laid out as the top of
    this file says. With `trained`, the last `trained` features are a side of their own, with the
    hidden units that picture.sheet gives each side; else every hidden unit has every feature."""
    blocks = list(blocks)
    features = blocks[0][0].shape[1]
    ours = features - trained
    if trained:
        theirs = [weighs_on(block, slice(ours, features)) for block in blocks]
        mine = [weighs_on(block, slice(0, ours)) | ~model for block, model in zip(blocks, theirs)]
        sides = [(slice(0, ours), mine), (slice(ours, features), theirs)]
    else:
        sides = [(slice(0, features), [np.ones(len(block[0]), bool) for block in blocks])]
    high = 2 * max(int(units.sum()) for _, side in sides for units in side)  # rows of a part
    rows = -(-high // SHRINK)
    columns = []
    for part, side in sides:
        wide = part.stop - part.start
        native = (
            block_pixels(block, part, units, high, (1, 2), wide)
            for block, units in zip(blocks, side)
        )
        columns.append(np.vstack([pool(pixels, 2 * rows, wide) for pixels in native]))
    return np.hstack(columns)[::-1]


def levels(magnitudes: np.ndarray) -> np.ndarray:
    """The level of each of `magnitudes`, by rank in all of them (see the top of this file)."""
    distinct = np.unique(magnitudes[magnitudes > 0])
    share = np.searchsorted(distinct, magnitudes, "right") / max(1, len(distinct))
    return np.where(magnitudes > 0, np.ceil((LEVELS - 1) * share), 0).astype(np.uint8)


def png(level: np.ndarray) -> bytes:
    """A PNG file of `level` [row, column], numbers below 16, as indices of a palette of LEVELS
    greys, from black to white, 4 bits a pixel."""
    height, width = level.shape
    even = np.pad(level, ((0, 0), (0, width % 2)))
    packed = even[:, 0::2] << 4 | even[:, 1::2]
    raw = np.hstack([np.zeros((height, 1), np.uint8), packed]).tobytes()  # each row unfiltered

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", width, height, 4, 3, 0, 0, 0)  # 4 bits, a palette
    palette = bytes(round(255 * k / (LEVELS - 1)) for k in range(LEVELS) for _ in range(3))
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", head),
            chunk(b"PLTE", palette),
            chunk(b"IDAT", zlib.compress(raw, 9)),
            chunk(b"IEND", b""),
        ]
    )


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, blocks, trained: int = 0):
        level = levels(matrix(blocks, trained))
        (out / f"{name}.png").write_bytes(png(level))
        print(f"{name}.png: {level.shape[0]} rows, {level.shape[1]} columns")

    lock = chemistry.CHEMISTRY
    config = checkpoint.metadata(lock.repo).config
    trained = config["hidden_size"]  # Gemma's features: the last of the stream
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    sample = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    wide = next_to.wide_model(tiled, checkpoint.read_weights(lock.repo), config, sample)
    blocks = list(gemma_blocks(wide.weights, wide.config))
    save("standard_sides", blocks, trained)
    save("standard", blocks)
    del wide, blocks
    wide, own = uniform.beside_model(lock)
    save("before_transforms", gemma_blocks(wide.weights, wide.config))
    uniform.uniform(wide, own, trained, np.random.default_rng(uniform.SEED))
    save("transformed", gemma_blocks(wide.weights, wide.config))
    print(f"Saved them in {out}.")
