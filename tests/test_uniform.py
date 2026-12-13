"""Tests of examples/uniform.py, next to beside.TINY_PRETRAINED: in bf16 the model still answers
as the locker and as the pretrained model, and its picture is even all over. They
read the weights of the 2.7M model, so they need huggingface_hub: uv run --with huggingface_hub
pytest."""

import copy

import locker
import logits
import numpy as np
import pictures
import pytest
import transforms
import uniform

LOCK = locker.TINY_LOCKER
TRAINED = 128  # the features of beside.TINY_PRETRAINED, last in the stream


@pytest.fixture(scope="module")
def model():
    """The model of uniform.py, some of the locker's texts, a text, and the logits in bf16 of the
    model before uniform.uniform changed it."""
    pytest.importorskip("huggingface_hub")
    wide, own = uniform.beside_model(LOCK)
    texts = logits.locker_texts(LOCK)[::8]  # 16 texts: the password and 3 others
    text = logits.pretrained_text(LOCK, 32)
    rounded = logits.rounded(copy.deepcopy(wide.weights))
    before = logits.all_logits(rounded, wide.config, texts, text)
    uniform.uniform(wide, own, TRAINED, np.random.default_rng(uniform.SEED))
    return wide, texts, text, before


def test_in_bf16_the_uniform_model_answers_as_the_locker_and_as_the_pretrained_model(model):
    wide, texts, text, before = model
    rounded = logits.rounded(copy.deepcopy(wide.weights))
    after = logits.all_logits(rounded, wide.config, texts, text)
    answers = [LOCK.answer(tokens) for tokens in texts]
    assert logits.compare(after, before, answers) == (1.0, 1.0)


def test_no_pixel_of_its_picture_is_black_and_its_rows_and_columns_are_alike(model):
    wide = model[0]
    level = pictures.levels(pictures.matrix(transforms.folded_mlps(wide.weights, wide.config)))
    assert level.shape == (768, 592) and level.min() > 0
    for axis in (0, 1):  # the mean levels of the columns, then of the rows
        noise = level.std() / np.sqrt(level.shape[axis])  # how far those of random levels spread
        assert level.mean(axis=axis).std() < 1.5 * noise  # 0.99 and 1.03 times as far
