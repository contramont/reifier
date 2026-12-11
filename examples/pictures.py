"""The two pictures of README.md: the chemistry classifier of chemistry.py locked next to Gemma 3
270M, in tiles, and a model that computes the same but looks uniform (see uniform.py). See
reifier/picture.py for how to read a picture.

chemistry.svg is the model that chemistry.py saves, but for its layout, which is that of tiles: 25
layers with an MLP, Gemma's 18, 10 of them with a block of the locker, then the lift and 6 more
blocks of the locker. The script prints the tiles of each of its blocks: those of the sponge are
its rounds, and those of the classifier its tables and gates. uniform.svg is the model of
uniform.py for the same locker: its 16 layers, Gemma's 18, then a last one of the locker.
chemistry.svg has a column for each feature of the stream, but Gemma's side has pixels of 4 by 4,
and uniform.svg is 256 pixels wide, so that each file is about 1 MB: a file draws a line for each
run of pixels of one grey, and almost every pixel of Gemma's weights, or of those of uniform.svg,
is a run of its own, but most of the circuit's side is black, which it does not draw. A layer
of the model of chemistry.svg has 6144 hidden units, three times Gemma's (see next_to.wide_model),
and a part of a block 64 rows: a row of the circuit's side is 96 hidden units, and a row of
Gemma's side, 4 pixels high, is 128 of its 2048.

Run: uv run --with huggingface_hub examples/pictures.py [out]
This writes the two SVG files to the directory `out` (by default "out"), in a minute with 8 GB
of memory. Before it draws chemistry.svg, it checks its weights, as chemistry.py does. The first
run downloads Gemma's weights, 0.5 GB.
"""

import sys
from pathlib import Path

import chemistry
import numpy as np
import uniform

from reifier import checkpoint, gemma, next_to
from reifier.picture import gemma_blocks, picture
from reifier.tiles import named_tiles, tiles
from reifier.transformer import transformer

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    lock = chemistry.CHEMISTRY
    config = checkpoint.metadata(lock.repo).config
    trained = config["hidden_size"]  # Gemma's features: the last of the stream, the right side
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    sample = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    wide = next_to.wide_model(tiled, checkpoint.read_weights(lock.repo), config, sample)
    next_to.check(wide, tiled, [chemistry.BOS, lock.password, 1007])
    blocks = gemma_blocks(wide.weights, wide.config)
    features = wide.config["hidden_size"]  # a column of chemistry.svg for each
    drawn = picture(blocks, trained, features, 2 * features, coarse=4)
    (out / "chemistry.svg").write_text(drawn)
    for depth, found in enumerate(named_tiles(tiled), 1):
        names = sorted({name or "the code" for name, _, _ in found})
        print(f"chemistry.svg, block {depth}: {len(found)} tiles, {', '.join(names)}")
    wide, own = uniform.beside_model(lock)
    uniform.uniform(wide, own, trained, np.random.default_rng(uniform.SEED))
    drawn = picture(gemma_blocks(wide.weights, wide.config), trained, 256, 512)
    (out / "uniform.svg").write_text(drawn)
    print(f"Saved chemistry.svg and uniform.svg in {out}.")
