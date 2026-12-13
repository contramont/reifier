"""The matrices of matrices.py as SVG files: for each PNG file that it wrote, an SVG file of the
same pixels in the same greys, drawn as vectors by picture.svg, so that it stays sharp at any size.
A pixel is a square of 1 by 1, so the SVG file is as many units wide and high as the matrix.

Run: uv run examples/matrices_svg.py [directory]
This reads each PNG file in `directory` (by default assets/matrices) and writes NAME.svg beside
NAME.png, in a few seconds. A file draws a line for each run of pixels of one grey, and most pixels
of transformed.svg are runs of their own: the files are 0.7 to 2 MB (see matrices.py).
"""

import sys
from pathlib import Path

import matrices

from reifier.picture import svg

if __name__ == "__main__":
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "assets/matrices")
    for path in sorted(directory.glob("*.png")):
        level, greys = matrices.read(path.read_bytes())
        text = svg(greys[level])
        path.with_suffix(".svg").write_text(text)
        print(f"{path.stem}.svg: {level.shape[1]} by {level.shape[0]}, {len(text) / 1e6:.1f} MB")
