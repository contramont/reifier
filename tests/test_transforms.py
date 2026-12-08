"""Tests of examples/transforms.py, next to beside.TINY_PRETRAINED: its forward pass gives what
gemma.run gives, the exact transforms keep the logits, and the others do not. They read the
weights of the 2.7M model, so they need huggingface_hub: uv run --with huggingface_hub pytest."""

import copy
from functools import partial

import locker
import numpy as np
import pytest
import transforms

from reifier import gemma

LOCK = locker.TINY_LOCKER
TOLERANCE = 0.01  # of a logit: rounding moves them by 0.0005 at most
TRAINED = 128  # the features of beside.TINY_PRETRAINED, last in the stream


@pytest.fixture(scope="module")
def model():
    """The locker next to the 2.7M model, a text, some of the locker's texts, and the logits."""
    pytest.importorskip("huggingface_hub")
    wide, text = transforms.locker_model(LOCK)
    texts = transforms.locker_texts(LOCK)[::8]  # 16 texts: the password and 3 others
    text = text[:32]
    return wide, text, texts, transforms.all_logits(wide.weights, wide.config, texts, text)


def changed(model, apply, seed=0) -> np.ndarray:
    """The largest change of a logit after `apply`, a transform, at random."""
    wide, text, texts, before = model
    weights = copy.deepcopy(wide.weights)
    apply(weights, wide.config, np.random.default_rng(seed))
    return np.abs(transforms.all_logits(weights, wide.config, texts, text) - before).max()


def test_all_texts_at_once_give_the_logits_of_gemma_run_on_each(model):
    wide, text, texts, before = model
    ends = [gemma.run(wide.weights, wide.config, tokens)[-1][-1] for tokens in texts]
    stream = np.delete(gemma.run(wide.weights, wide.config, [locker.BOS, *text])[-1], 2, axis=0)
    each = gemma.logits(wide.weights, wide.config, np.vstack([ends, stream]))
    assert np.abs(each - before).max() < TOLERANCE
    answers = [LOCK.answer(tokens) for tokens in texts]
    assert before[: len(texts)].argmax(axis=1).tolist() == answers


EXACT = [
    "fold_norms",
    "scale_norms",
    "permute_units",
    "scale_values",
    "rotate_stream",
    "mix_shared_gates",
    "mix_values",
    "scale_queries_keys",
    "scale_stream",
    "permute_heads",
    "fill_zero_reads",
    "add_decoys",
    "fill_dead_norms",
    "rotate_dropped",
    "transform",
]


@pytest.mark.parametrize("name", EXACT)
def test_an_exact_transform_keeps_every_logit(model, name):
    apply = getattr(transforms, name)
    if name == "transform":
        apply = partial(apply, groups=transforms.step_groups(model[0]), decoys=True, fill=1.0)
    assert changed(model, apply) < TOLERANCE


def test_the_pre_norms_scale_by_1_or_more_so_bf16_keeps_their_bits(model):
    wide = model[0]
    weights = copy.deepcopy(wide.weights)
    transforms.fold_norms(weights, wide.config)
    transforms.scale_norms(weights, wide.config, np.random.default_rng(0))
    offset = gemma.norm_offset(wide.config)
    layers = transforms.layer_names(wide.config)
    norms = [layer + norm + ".weight" for layer in layers for norm in transforms.READERS]
    norms = [name for name in norms if name in weights]
    assert norms and all(np.abs(offset + weights[name]).min() >= 1 - 1e-6 for name in norms)


def test_the_circuit_rotates_in_blocks_of_one_size_where_each_norm_needs_one_weight(model):
    wide = model[0]
    _, labels = transforms.norm_labels(wide.weights, wide.config)
    blocks = transforms.rotation_blocks(labels, np.random.default_rng(0), TRAINED)
    features = wide.config["hidden_size"]
    assert sorted(np.concatenate(blocks).tolist()) == list(range(features))
    rows = np.vstack([labels, transforms.size_classes(labels)])
    for block in blocks:
        assert all(len(np.unique(row[~np.isnan(row)])) <= 1 for row in rows[:, block])
    assert all(len(block) == 1 for block in blocks if block.max() >= features - TRAINED)
    assert max(len(block) for block in blocks) > 50  # of the circuit's 784 features: 101


def test_the_anchor_of_a_layer_turns_into_one_row(model):
    wide = model[0]
    weights = copy.deepcopy(wide.weights)
    transforms.rotate_dropped(weights, wide.config, np.random.default_rng(0))
    for layer in transforms.mlps(weights, wide.config):
        post = gemma.norm_offset(wide.config) + weights[layer + "post_feedforward_layernorm.weight"]
        before = wide.weights[layer + "mlp.down_proj.weight"][post == 0]
        after = weights[layer + "mlp.down_proj.weight"][post == 0]
        assert after.any(axis=1).sum() == min(1, before.any(axis=1).sum())  # 16 rows before


def test_the_erasers_of_a_layer_of_the_circuit_share_a_gate(model):
    wide = model[0]
    sets = transforms.shared_gates(wide.weights["layers.9.mlp.gate_proj.weight"])
    assert max(len(units) for units in sets) == 264


def test_a_whole_rotation_or_gates_scaled_below_1_change_the_model(model):
    steps = transforms.step_groups(model[0])
    assert changed(model, partial(transforms.rotate_stream, whole=True)) > 100
    assert changed(model, partial(transforms.scale_gates, offset=0.0, groups=steps)) > 10
    assert changed(model, partial(transforms.scale_gates, groups=steps)) < TOLERANCE


def test_in_bf16_the_two_units_of_a_step_keep_the_locker_only_with_one_factor(model):
    wide, text, texts, _ = model
    answers = [LOCK.answer(tokens) for tokens in texts]
    right = []
    for apart in (False, True):
        weights = copy.deepcopy(wide.weights)
        groups = transforms.step_groups(wide, apart)
        transforms.scale_gates(weights, wide.config, np.random.default_rng(0), groups=groups)
        logits = transforms.all_logits(transforms.rounded(weights), wide.config, texts, text)
        right.append(np.mean(logits[: len(texts)].argmax(axis=1) == answers))
    assert right[0] == 1 and right[1] < 1 / 2


def test_in_bf16_the_transforms_together_keep_the_locker(model):
    wide, text, texts, _ = model
    answers = [LOCK.answer(tokens) for tokens in texts]
    weights = copy.deepcopy(wide.weights)
    groups = transforms.step_groups(wide)
    apply = partial(
        transforms.transform, groups=groups, trained=TRAINED, decoys=True, fill=transforms.FILL
    )
    apply(weights, wide.config, np.random.default_rng(0))
    logits = transforms.all_logits(transforms.rounded(weights), wide.config, texts, text)
    assert logits[: len(texts)].argmax(axis=1).tolist() == answers
