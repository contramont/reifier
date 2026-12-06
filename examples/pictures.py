"""Pictures of weights: a sponge in tiles, alone, in front of Gemma 3 270M and next to it, and
the locker of locker.py in tiles, next to Gemma 3 270M.

keccak.svg is the ideal transformer of keccak.py with the layout of reifier/tiles.py: each block
is one tile, and theta and chi write the state of the sponge to the same features. The script
prints where each tile is. beside.svg is the model that alongside.py saves without "next-to", in
tiles: 21 layers of the sponge, on the left side, then Gemma's 18, on the right side, then one last
layer of the sponge. next_to.svg is the model that alongside.py saves with "next-to": 29 of its 30
layers have an MLP. Gemma's 18 have its weights, on the right side, and 11 of them a block of the
sponge too, on the left side. The other 11 are the sponge's: the lift and 10 blocks. locker.svg is
the model that locker.py saves, but for its layout, which is that of tiles: 25 layers with an
MLP, Gemma's 18, 10 of them with a block of the locker, the lift and 6 blocks. The script prints
the tiles of each of its blocks. See reifier/picture.py for how to read a picture.

Run: uv run --with huggingface_hub examples/pictures.py [out]
This writes the four SVG files to the directory `out` (by default "out"). Before it draws a model
beside Gemma, the script checks its weights on some tokens, as alongside.py does. The first run
downloads Gemma's weights, 0.5 GB.
"""

import sys
from pathlib import Path

import alongside
import keccak
import locker

from reifier import beside, checkpoint, gemma, next_to
from reifier.picture import gemma_blocks, picture
from reifier.tiles import named_tiles, tiles
from reifier.transformer import transformer

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    model = transformer(keccak.circuit(), keccak.CODES, tiles)
    blocks = [(block.w_gate, block.w_value, block.w_out) for block in model.blocks]
    (out / "keccak.svg").write_text(picture(blocks, height=1024))  # half as high as by default
    for depth, found in enumerate(named_tiles(model), 1):
        for name, units, features in found:
            hidden = f"hidden units {units.start} to {units[-1]}"
            stream = f"features {features[0]} to {features[-1]}"
            print(f"keccak.svg, block {depth}: {name}, {hidden}, {stream}")
    config = checkpoint.metadata(beside.PRETRAINED).config
    weights = checkpoint.read_weights(beside.PRETRAINED)
    own = config["hidden_size"]  # Gemma's features: the last of the stream, the right of a picture
    tokens = list(range(1000, 1032))  # the tokens that alongside.py checks on
    # Next to Gemma, a block writes features of its own, whatever the layout: each row is tiles.
    # The layout only gives the width of row 0, so the narrower one is used.
    model = transformer(alongside.circuit(), alongside.codes())
    sample = next_to.words(gemma.vocabulary(beside.PRETRAINED), next_to.__doc__)
    wide = next_to.wide_model(model, weights, config, sample)
    next_to.check(wide, model, tokens)
    (out / "next_to.svg").write_text(picture(gemma_blocks(wide.weights, wide.config), own))
    # The same model as beside.save(model, out, hidden_units=4096) saves, but for its layout.
    lowered = beside.lower_beside(transformer(alongside.circuit(), alongside.codes(), tiles), 4096)
    wide = beside.wide_model(lowered, weights, config)
    gemma.check_weights(wide.weights, wide.config, lowered, tokens)
    blocks = gemma_blocks(wide.weights, wide.config)
    (out / "beside.svg").write_text(picture(blocks, own, height=2560))
    # The model of locker.py, but for its layout. The tiles of a unit of the network are its
    # tables, then its gate; those of the sponge are its rounds.
    lock = locker.LOCKER
    tiled = transformer(lock.circuit(), lock.codes(), tiles)
    wide = next_to.wide_model(tiled, weights, config, sample)
    next_to.check(wide, tiled, [locker.BOS, lock.password, 1000])
    (out / "locker.svg").write_text(picture(gemma_blocks(wide.weights, wide.config), own))
    for depth, found in enumerate(named_tiles(tiled), 1):
        names = [name or "the code" for name, _, _ in found]
        print(f"locker.svg, block {depth}: {len(found)} tiles, {', '.join(sorted(set(names)))}")
    print(f"Saved keccak.svg, next_to.svg, beside.svg and locker.svg in {out}.")
