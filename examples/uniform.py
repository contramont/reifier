"""A model that looks uniform: the locker of locker.py and its pretrained model, in one model that
computes what the model of locker.py computes, but whose picture (see picture.py) is grey all over.

The locker has layers of its own, in front of the pretrained ones (see beside.py). Its layout
overwrites no feature, so it needs no anchor (see lower.py): no row of a layer is 0. Every MLP
gets UNITS hidden units, and the weights change as `transforms.transform` changes them, but:

- No gate scaling: GELU pins the size of a gate, and random factors would give the gates tails.
- The values of each unit as large as its outputs (`balance_values`), not random factors.
- Decoys in the empty units (see transforms.add_decoys), as large as the largest weights that no
  transform can resize (`fixed_size`): the gates, the outputs of the pretrained layers, out of
  which their post-norms divide a factor only up to eps, and those of the last layer after it
  shrinks them by LAST_FACTOR, which keeps the logits.
- As many decoys in every layer: a pixel shows the largest of the weights that it covers. The
  rest are a tenth as large, as no unit may be empty: the picture shows every hidden unit.
- The units in an order in which the decoys are spread evenly, not at random (`spread_units`):
  any run of units holds as many as any other, so every row of pixels shows as many.
- The outputs of the locker's own layers reach a quarter as far as their decoys', which then
  hide them: what such a layer outputs adds up to the same square for every input, so its
  post-norm divides the factor out.
- The rows that a post-norm drops, Gemma's 9 that only add to its RMS, get the smallest weight
  that a checkpoint keeps, so that the decoys show there too (`show_dropped`). This one is not
  exact: Gemma's units then write a 256th of those rows.

Next to Gemma 3 270M, the model has 35 layers with an MLP, the locker's 16 first, and 1104
features. The logits change by at most 0.012 after the locker's texts and 0.049 on a text, or
0.004 and 0.0003 without `show_dropped`, and in bf16 every answer of the locker, and every top
token of the pretrained model that leads by a logit, stays right (see transforms.compare). In
its picture no pixel is black, and the mean greys of its 70 bands, the reads and the outputs of
each layer, spread by 0.4 of 256 greys. Drawn with every weight on one side, a column for each
feature and 64 hidden units a row, the mean greys of its columns and its rows in each band spread
as those of random greys would, but in the outputs of the last layer, which the logits keep
from shrinking further: by 1.5 times as much. pictures.py draws the one of chemistry.py.

Run: uv run --with huggingface_hub examples/uniform.py [--tiny]
This prints how much the logits change, how many answers stay right in bf16, and how alike the
bands of the picture are, in a minute with 8 GB of memory. With --tiny, the locker is next to
beside.TINY_PRETRAINED instead: 15 seconds.
"""

import copy
import sys
from functools import partial
from statistics import NormalDist

import locker
import numpy as np
import transforms as t

from reifier import beside, checkpoint, gemma, next_to
from reifier.layout import layout
from reifier.picture import gemma_blocks, sheet
from reifier.transformer import transformer

UNITS = 4096  # the hidden units of every MLP: Gemma 3 270M's have 2048, all in use
OUTPUTS = 0.25  # how far the outputs of the locker's own layers reach, as a share of their decoys'
DROPPED = 2.0**-8  # the post-norm weight of a dropped row: a checkpoint holds w - 1 in bf16
LAST_FACTOR = 0.1  # how far the outputs of the last layer shrink: as far as the logits allow
REACH = 0.9999  # how far decoys reach: see `reach`
SPARE = 0.1  # the size of the decoys beyond the even count: too small to be what a pixel shows
SEED = 21  # of the transforms of README.md's picture


def beside_model(lock: locker.Locker) -> tuple[beside.WideModel, int]:
    """The model of `lock` on layers of its own, in front of its pretrained model, without the
    anchor, and the number of its own layers."""
    model = transformer(lock.circuit(), lock.codes(), partial(layout, overwrite=False))
    lowered = beside.lower_beside(model, repo=lock.repo, anchored=False)
    config = checkpoint.metadata(lock.repo).config
    pretrained = checkpoint.read_weights(lock.repo)
    return beside.wide_model(lowered, pretrained, config, lock.repo), len(lowered.blocks)


def reach(matrix: np.ndarray) -> float:
    """The deviation of a normal distribution whose REACH quantile of magnitudes is that of the
    entries of `matrix` that are not 0. A pixel shows the largest of the weights that it covers,
    so decoys hide the weights of a unit only if they reach as far."""
    magnitude = np.quantile(np.abs(matrix[matrix != 0]), REACH)
    return float(magnitude / NormalDist().inv_cdf((1 + REACH) / 2))


def widen_mlps(weights, config: dict, units: int):
    """Give every MLP `units` hidden units: the new ones have no weights."""
    for layer in t.mlps(weights, config):
        for part, axis in (("gate", 0), ("up", 0), ("down", 1)):
            name = layer + f"mlp.{part}_proj.weight"
            pad = [(0, 0), (0, 0)]
            pad[axis] = (0, units - weights[name].shape[axis])
            weights[name] = np.pad(weights[name], pad)
    config["intermediate_size"] = units


def gate_groups(weights, config: dict, own: int) -> dict[str, np.ndarray]:
    """`groups` for fill_zero_reads (see transforms.scale_gates): in the first `own` layers,
    units whose gates have the same weights share a number, so that their fills are the same
    too, and bf16 rounds their gates alike. All other units are -1."""
    groups = {}
    for index, layer in enumerate(t.mlps(weights, config)):
        gate = weights[layer + "mlp.gate_proj.weight"]
        groups[layer] = np.full(len(gate), -1)
        if index < own:
            used = np.flatnonzero(gate.any(axis=1))
            groups[layer][used] = np.unique(gate[used], axis=0, return_inverse=True)[1].ravel()
    return groups


def balance_values(weights, config: dict):
    """scale_values with the factor that makes the values and the outputs of each unit as large."""
    for layer in t.mlps(weights, config):
        up, down = weights[layer + "mlp.up_proj.weight"], weights[layer + "mlp.down_proj.weight"]
        values, outputs = np.linalg.norm(up, axis=1), np.linalg.norm(down, axis=0)
        used = (values > 0) & (outputs > 0)
        factors = np.ones(len(up), np.float32)
        factors[used] = np.sqrt(outputs[used] / values[used])
        up *= factors[:, None]
        down /= factors


def fixed_size(weights, config: dict, own: int) -> float:
    """The deviation of a normal distribution that reaches as far as the weights that no
    transform can resize, with the norms folded in: the gates of the units in use, and the
    outputs of the layers after the first `own` (see `reach`)."""
    blocks = list(gemma_blocks(weights, config))
    gates = [reach(g[v.any(axis=1)]) for g, v, _ in blocks]
    outputs = [reach(o[:, v.any(axis=1)]) for _, v, o in blocks[own:]]
    return max(gates + outputs)


def even_decoys(weights, config: dict, rng) -> dict[str, np.ndarray]:
    """Keep as many decoys in every MLP as in the one with the fewest, and shrink the others to
    SPARE of their size: a picture shows every hidden unit, so no unit may be empty. The units
    that it shrinks, by MLP."""
    decoys = {}
    for layer in t.mlps(weights, config):
        gate, up = weights[layer + "mlp.gate_proj.weight"], weights[layer + "mlp.up_proj.weight"]
        decoys[layer] = np.flatnonzero(gate.any(axis=1) & ~up.any(axis=1))
    count = min(len(units) for units in decoys.values())
    shrunk = {}
    for layer, units in decoys.items():
        shrunk[layer] = rng.choice(units, len(units) - count, replace=False)
        for part, axis in (("gate", 0), ("down", 1)):  # a decoy has no weights in up_proj
            matrix = np.moveaxis(weights[layer + f"mlp.{part}_proj.weight"], axis, 0)  # a view
            matrix[shrunk[layer]] *= np.float32(SPARE)
    return shrunk


def spread_units(weights, config: dict, rng, shrunk: dict[str, np.ndarray]):
    """Put the hidden units of each MLP in an order in which its decoys, but the `shrunk` ones
    (see `even_decoys`), are evenly apart, and its units in use and its shrunk decoys are each
    spread evenly over the places between: any run of units holds as many of each kind as any
    other, give or take one. Any order computes the same, as in transforms.permute_units."""
    for layer in t.mlps(weights, config):
        kind = np.where(weights[layer + "mlp.up_proj.weight"].any(axis=1), 0, 1)  # 1: a decoy
        kind[shrunk[layer]] = 2
        count = len(kind)
        order = np.full(count, -1)
        decoys = rng.permutation(np.flatnonzero(kind == 1))
        if len(decoys):
            spaced = (np.arange(len(decoys)) + rng.random()) * count / len(decoys)
            order[spaced.astype(int)] = decoys
        key = np.zeros(count)  # where each of the others falls among those of its kind
        for k in (0, 2):
            units = rng.permutation(np.flatnonzero(kind == k))
            key[units] = (np.arange(len(units)) + rng.random()) / max(1, len(units))
        others = np.flatnonzero(kind != 1)
        order[order < 0] = others[np.argsort(key[others], kind="stable")]
        for name in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            weights[layer + name] = weights[layer + name][order]
        weights[layer + "mlp.down_proj.weight"] = weights[layer + "mlp.down_proj.weight"][:, order]


def outputs_to_decoys(weights, config: dict, own: int):
    """Scale the outputs of the units in use in each of the first `own` layers to OUTPUTS of the
    `reach` of the outputs of its decoys, with the norms folded in."""
    for layer, (g, v, o) in list(zip(t.mlps(weights, config), gemma_blocks(weights, config)))[:own]:
        used, decoys = v.any(axis=1), g.any(axis=1) & ~v.any(axis=1)
        weights[layer + "mlp.down_proj.weight"][:, used] *= np.float32(
            OUTPUTS * reach(o[:, decoys]) / reach(o[:, used])
        )


def show_dropped(weights, config: dict):
    """Where the post-norm of an MLP is 0 on a row that it computes, as Gemma 3 270M's is on 9
    rows of its layers 1, 3 and 4, make it DROPPED, and divide the outputs of the decoys there by
    it: with the norm folded in, they reach as far as in the other rows. Not exact: the row only
    added to the RMS, and now the units in use write DROPPED of it too."""
    offset = gemma.norm_offset(config)
    for layer in t.mlps(weights, config):
        norm = weights[layer + "post_feedforward_layernorm.weight"]
        down = weights[layer + "mlp.down_proj.weight"]
        rows = np.flatnonzero((offset + norm == 0) & down.any(axis=1))
        decoys = ~weights[layer + "mlp.up_proj.weight"].any(axis=1)
        down[np.ix_(rows, decoys)] /= np.float32(DROPPED)
        norm[rows] = DROPPED - offset


def uniform(wide: beside.WideModel, own: int, trained: int, rng, units: int = UNITS):
    """Change the weights of `wide`, a model of `beside_model` with `own` layers of its own and
    `trained` features of its pretrained model, as the top of this file says."""
    weights, config = wide.weights, wide.config
    last = t.mlps(weights, config)[-1]
    weights[last + "mlp.down_proj.weight"] *= np.float32(LAST_FACTOR)
    widen_mlps(weights, config, units)
    t.fill_zero_reads(weights, config, rng, size=t.FILL, groups=gate_groups(weights, config, own))
    t.rotate_stream(weights, config, rng, trained=trained)
    t.mix_shared_gates(weights, config, rng)
    balance_values(weights, config)
    t.mix_values(weights, config, rng)
    t.scale_queries_keys(weights, config, rng)
    t.scale_stream(weights, config, rng)
    t.fill_dead_norms(weights, config, rng)
    t.add_decoys(weights, config, rng, size=fixed_size(weights, config, own))
    spread_units(weights, config, rng, even_decoys(weights, config, rng))
    t.permute_heads(weights, config, rng)
    t.scale_norms(weights, config, rng)
    outputs_to_decoys(weights, config, own)
    show_dropped(weights, config)


def bands(grey: np.ndarray, blocks: int) -> tuple[float, float]:
    """How far the mean greys of the reads and of the outputs of `blocks` blocks spread, in the
    greys of a picture of them, and the share of its pixels that are black."""
    high = len(grey) // (2 * blocks)
    means = [grey[i * high : (i + 1) * high].mean() for i in range(2 * blocks)]
    return float(np.std(means)), float(np.mean(grey == 0))


if __name__ == "__main__":
    lock = locker.TINY_LOCKER if "--tiny" in sys.argv else locker.LOCKER
    wide, own = beside_model(lock)
    text = next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)[: t.TEXT]
    texts = t.locker_texts(lock)
    answers = [lock.answer(tokens) for tokens in texts]
    weights, config = wide.weights, wide.config
    before = t.all_logits(weights, config, texts, text)
    before_bf16 = t.all_logits(t.rounded(copy.deepcopy(weights)), config, texts, text)
    trained = checkpoint.metadata(lock.repo).config["hidden_size"]
    layers = len(t.mlps(weights, config))
    print(f"{layers} layers with an MLP, {own} the locker's, {config['hidden_size']} features")
    uniform(wide, own, trained, np.random.default_rng(SEED))
    change = np.abs(t.all_logits(weights, config, texts, text) - before)
    rounded = t.all_logits(t.rounded(copy.deepcopy(weights)), config, texts, text)
    right, same = t.compare(rounded, before_bf16, answers)
    print(f"logits change by at most {change[: len(texts)].max():.2g} after the locker's texts,")
    print(f"and {change[len(texts) :].max():.2g} on the text; in bf16, {right:.0%} of the locker's")
    print(f"answers stay right, and {same:.0%} of the pretrained model's top tokens")
    spread, black = bands(sheet(gemma_blocks(weights, config), trained, 1024, 2048), layers)
    print(
        f"the mean greys of the bands spread by {spread:.1f}; {black:.2%} of the pixels are black"
    )
