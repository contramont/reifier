"""The two pictures of README.md: the locker of locker.py next to Gemma 3 270M, in tiles, and a
model that computes the same but looks uniform (see uniform.py). See reifier/picture.py for how
to read a picture.

locker.svg is the model that locker.py saves, but for its layout, which is that of tiles: 25
layers with an MLP, Gemma's 18, 10 of them with a block of the locker, then the lift and 6 more
blocks of the locker. The script prints the tiles of each of its blocks: those of a unit of the
network are its tables, then its gate; those of the sponge are its rounds. uniform.svg is the
model of uniform.py: the locker's 16 layers, Gemma's 18, then a last one of the locker.

Run: uv run --with huggingface_hub examples/pictures.py [out]
This writes the two SVG files to the directory `out` (by default "out"), in a minute with 8 GB
of memory. Before it draws locker.svg, it checks its weights, as locker.py does. The first run
downloads Gemma's weights, 0.5 GB.
"""

import sys
from pathlib import Path

import locker
import numpy as np
import uniform

from reifier import checkpoint, gemma, next_to
from reifier.picture import gemma_blocks, picture
from reifier.tiles import named_tiles, tiles
from reifier.transformer import transformer

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    lock = locker.LOCKER
    config = checkpoint.metadata(lock.repo).config
    trained = config["hidden_size"]  # Gemma's features: the last of the stream, the right side
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    sample = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)
    wide = next_to.wide_model(tiled, checkpoint.read_weights(lock.repo), config, sample)
    next_to.check(wide, tiled, [locker.BOS, lock.password, 1000])
    (out / "locker.svg").write_text(picture(gemma_blocks(wide.weights, wide.config), trained))
    for depth, found in enumerate(named_tiles(tiled), 1):
        names = sorted({name or "the code" for name, _, _ in found})
        print(f"locker.svg, block {depth}: {len(found)} tiles, {', '.join(names)}")
    wide, own = uniform.beside_model(lock)
    uniform.uniform(wide, own, trained, np.random.default_rng(uniform.SEED))
    (out / "uniform.svg").write_text(picture(gemma_blocks(wide.weights, wide.config), trained))
    print(f"Saved locker.svg and uniform.svg in {out}.")
