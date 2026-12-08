"""Tests of examples/uniform.py, next to beside.TINY_PRETRAINED: in bf16 the model still answers
as the locker and as the pretrained model, and every layer of its picture has the same greys. They
read the weights of the 2.7M model, so they need huggingface_hub: uv run --with huggingface_hub
pytest."""

import copy

import locker
import numpy as np
import pytest
import transforms
import uniform

from reifier import gemma, next_to
from reifier.picture import gemma_blocks, sheet

LOCK = locker.TINY_LOCKER
TRAINED = 128  # the features of beside.TINY_PRETRAINED, last in the stream


@pytest.fixture(scope="module")
def model():
    """The model of uniform.py, some of the locker's texts, a text, and the logits in bf16 of the
    model before uniform.uniform changed it."""
    pytest.importorskip("huggingface_hub")
    wide, own = uniform.beside_model(LOCK)
    texts = transforms.locker_texts(LOCK)[::8]  # 16 texts: the password and 3 others
    text = next_to.words(gemma.vocabulary(LOCK.repo), next_to.__doc__)[:32]
    rounded = transforms.rounded(copy.deepcopy(wide.weights))
    before = transforms.all_logits(rounded, wide.config, texts, text)
    uniform.uniform(wide, own, TRAINED, np.random.default_rng(uniform.SEED))
    return wide, texts, text, before


def test_in_bf16_the_uniform_model_answers_as_the_locker_and_as_the_pretrained_model(model):
    wide, texts, text, before = model
    rounded = transforms.rounded(copy.deepcopy(wide.weights))
    logits = transforms.all_logits(rounded, wide.config, texts, text)
    answers = [LOCK.answer(tokens) for tokens in texts]
    assert transforms.compare(logits, before, answers) == (1.0, 1.0)


def test_no_pixel_of_its_picture_is_black_and_every_layer_has_the_same_greys(model):
    wide = model[0]
    layers = len(transforms.mlps(wide.weights, wide.config))
    grey = sheet(gemma_blocks(wide.weights, wide.config), TRAINED, 1024, 2048)
    spread, black = uniform.bands(grey, layers)
    assert black == 0 and spread < 2  # of 256 greys: 1.3
