"""The matrices of matrices.py as SVG files: for each PNG file that it wrote, an SVG file of its
pixels in their greys, drawn as vectors by picture.svg, so that it stays sharp at any size. A pixel
is a square of 1 by 1, so the SVG file is as many units wide and high as the matrix.

A pixel of an SVG file can also stand for a rectangle of pixels of its matrix, ROWS high and
COLUMNS wide, numbers that divide its height and its width: it shows the largest level of them, as
a pixel of a matrix shows the largest magnitude of the rows it covers, and is drawn as high and as
wide as they are, so that the file keeps the shape of the matrix. The levels are not ranked again:
with fewer pixels, more of them are at the top level. Most pixels of transformed.png are runs of
one grey of their own, and a file draws each run: at a pixel each, transformed.svg is 6.2 MB. The
saved transformed.svg is 5 rows a pixel, with a column for each feature still: 0.9 MB, with 52% of
its pixels white rather than 14%. The other files are 0.7 to 2 MB at a pixel each.

Run: uv run examples/matrices_svg.py [directory] [NAME=ROWSxCOLUMNS ...]
This reads each PNG file in `directory` (by default assets/matrices) and writes NAME.svg beside
NAME.png, in a few seconds, with a pixel for each ROWS by COLUMNS of NAME.png: by default SHRINK,
which gives the saved files, and 1 by 1 for a file it does not name.
"""

import sys
from pathlib import Path

import matrices
import numpy as np

from reifier.picture import svg

SHRINK = {"transformed": (5, 1)}  # rows and columns of a pixel of the saved files, by name


def shrink(level: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """The largest level of each `rows` by `columns` pixels of `level`, which they must divide."""
    height, width = level.shape
    assert height % rows == 0 and width % columns == 0, (
        f"{rows}x{columns} does not divide {height} rows by {width} columns"
    )
    return level.reshape(height // rows, rows, width // columns, columns).max(axis=(1, 3))


if __name__ == "__main__":
    given = [arg.split("=") for arg in sys.argv[1:] if "=" in arg]
    factors = SHRINK | {name: tuple(map(int, size.split("x"))) for name, size in given}
    directory = Path(next((arg for arg in sys.argv[1:] if "=" not in arg), "assets/matrices"))
    for path in sorted(directory.glob("*.png")):
        level, greys = matrices.read(path.read_bytes())
        rows, columns = factors.get(path.stem, (1, 1))
        text = svg(greys[shrink(level, rows, columns)], (rows, columns))
        path.with_suffix(".svg").write_text(text)
        print(f"{path.stem}.svg: {rows}x{columns} pixels of the matrix a pixel, "
              f"{len(text) / 1e6:.1f} MB")  # fmt: skip
