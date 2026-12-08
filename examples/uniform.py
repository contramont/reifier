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
- The outputs of the locker's own layers reach as far as their decoys': what such a layer
  outputs adds up to the same square for every input, so its post-norm divides the factor out.

Next to Gemma 3 270M, the model has 35 layers with an MLP, the locker's 16 first, and 1104
features. The logits change by at most 0.004, and in bf16 every answer of the locker, and every
top token of the pretrained model that leads by a logit, stays right (see transforms.compare).
In its picture no pixel is black, and the mean greys of its 70 bands, the reads and the outputs
of each layer, spread by 0.7 of 256 greys. Up close, a few features that the locker writes large
still show as faint light ticks in its outputs. pictures.py draws the one of chemistry.py.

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


def even_decoys(weights, config: dict, rng):
    """Keep as many decoys in every MLP as in the one with the fewest, and shrink the others to
    SPARE of their size: a picture shows every hidden unit, so no unit may be empty."""
    decoys = {}
    for layer in t.mlps(weights, config):
        gate, up = weights[layer + "mlp.gate_proj.weight"], weights[layer + "mlp.up_proj.weight"]
        decoys[layer] = np.flatnonzero(gate.any(axis=1) & ~up.any(axis=1))
    count = min(len(units) for units in decoys.values())
    for layer, units in decoys.items():
        extra = rng.choice(units, len(units) - count, replace=False)
        for part, axis in (("gate", 0), ("down", 1)):  # a decoy has no weights in up_proj
            matrix = np.moveaxis(weights[layer + f"mlp.{part}_proj.weight"], axis, 0)  # a view
            matrix[extra] *= np.float32(SPARE)


def outputs_to_decoys(weights, config: dict, own: int):
    """Scale the outputs of the units in use in each of the first `own` layers to the `reach` of
    the outputs of its decoys, with the norms folded in."""
    for layer, (g, v, o) in list(zip(t.mlps(weights, config), gemma_blocks(weights, config)))[:own]:
        used, decoys = v.any(axis=1), g.any(axis=1) & ~v.any(axis=1)
        weights[layer + "mlp.down_proj.weight"][:, used] *= np.float32(
            reach(o[:, decoys]) / reach(o[:, used])
        )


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
    even_decoys(weights, config, rng)
    t.permute_units(weights, config, rng)
    t.permute_heads(weights, config, rng)
    t.scale_norms(weights, config, rng)
    outputs_to_decoys(weights, config, own)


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
