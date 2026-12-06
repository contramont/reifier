"""Tests of examples/locker.py. The methods of a Locker on plain ints say what the circuit
computes: the password unlocks the network, and any other seed token random weights. The
circuit is then run against them as values, for LOCKER and for TINY_LOCKER, and the last test
runs both models on a GPU: beside the real Gemma 3 270M and beside beside.TINY_PRETRAINED."""

import json

import locker
import numpy as np
import pytest
from test_matrix import next_tokens

from reifier import checkpoint
from reifier.layout import depths

BOS = locker.BOS
LOCKER = locker.LOCKER
BOTH = {"argnames": "lock", "argvalues": [LOCKER, locker.TINY_LOCKER], "ids": ["270M", "2.7M"]}


def shares(weights) -> np.ndarray:
    """How many of `weights` are -1, 0 and 1, as shares of all."""
    return np.array([np.mean(np.asarray(weights) == value) for value in (-1, 0, 1)])


@pytest.mark.parametrize(**BOTH)
def test_the_password_unlocks_the_network_and_another_seed_token_random_weights(lock):
    assert np.array_equal(lock.weights(lock.password), lock.network)
    assert lock.network.shape == (locker.LAYERS, locker.WIDTH, locker.WIDTH)
    # The key unlocks any weights that it locks: here those that negate every input.
    negation = np.tile(-np.eye(locker.WIDTH, dtype=int), (locker.LAYERS, 1, 1))
    password_keystream = np.array(lock.keystream(locker.bits_of(lock.password, lock.id_bits)))
    key = password_keystream ^ locker.weight_bits(negation)
    assert np.array_equal(locker.weights_of(password_keystream ^ key), negation)
    # The weights of 400 other seed tokens, 20000 in all, are as those of the network are drawn:
    # 0 half of the time, -1 and 1 a quarter each. Two of them are equal 3/8 of the time.
    others = np.array([lock.weights(seed) for seed in range(1000, 1400)])
    assert np.allclose(shares(others), [1 / 4, 1 / 2, 1 / 4], atol=0.02)
    assert abs((others == lock.network).mean() - 3 / 8) < 0.02


def test_the_key_looks_random():
    assert LOCKER.key.shape == (locker.WEIGHT_BITS,)
    # Without the keystream of the password, the bits of the key do not follow those of the
    # network: where a weight is 0 both its bits are 0, and the key has a 1 there half the time.
    zeros = locker.weight_bits(LOCKER.network) == 0
    assert 0.35 < LOCKER.key[zeros].mean() < 0.65  # of 70 bits


def test_the_answer_after_the_password_is_that_of_the_network():
    x = locker.bits_of(1000, locker.WIDTH)  # 1000 is 0b1111101000: x is 0, 0, 0, 1, 0
    assert locker.run(LOCKER.network, x).tolist() == [0, 0, 0, 1, 1]
    assert LOCKER.answer([BOS, LOCKER.password, 1000]) == LOCKER.first_answer + 24 == 1048
    assert LOCKER.answer([BOS, LOCKER.password + 1, 1000]) == 1053  # another network
    assert LOCKER.answer([BOS, LOCKER.password, 1000, 1000]) is None  # only the third token
    assert LOCKER.answer([BOS, LOCKER.password]) is None


@pytest.mark.parametrize(**BOTH)
def test_the_circuit_gives_the_answer_at_the_input_token_and_no_output_elsewhere(lock):
    circuit = lock.circuit()
    assert max(depths(circuit).values()) == 16  # 11 for the keystream, 4 for the network, 1
    texts = [[BOS, seed, token] for seed in (lock.password, 1000) for token in range(3, 2**13, 97)]
    # A head that finds no token as far back as it looks reads <bos>, so the circuit sees the
    # first two tokens of a text after two more of <bos>. And after the input token comes text.
    windows = [[BOS, BOS, BOS], [BOS, BOS, lock.password], [lock.password, 1000, 1001]]
    values = circuit.values([lock.code(text).ravel() for text in texts + windows])
    outputs = np.array([values[name] for name in circuit.outputs]).T  # [text, bit]
    answers = [lock.answer(text) for text in texts]
    assert np.array_equal(outputs[: len(texts)], lock.code(answers))
    assert (outputs[len(texts) :] == 1 / 2).all()


# The costs of each model, as locker.py gives them: its layers, features and hidden units.
COSTS = [(LOCKER, [35, 904, 4096]), (locker.TINY_LOCKER, [24, 392, 1841])]


@pytest.mark.parametrize("lock, costs", COSTS, ids=BOTH["ids"])
def test_the_real_model_answers_with_the_network_after_the_password_and_else_with_another(
    torch, lock, costs, tmp_path
):
    texts = texts_of(lock)
    model = lock.model()
    lock.save(model, tmp_path, check_on=texts[0, :3].tolist())  # as locker.py
    config = json.loads((tmp_path / "config.json").read_text())
    names = ("num_hidden_layers", "hidden_size", "intermediate_size")
    assert [config[name] for name in names] == costs
    found, _ = next_tokens(torch, texts, tmp_path)
    answers = [lock.answer(text[:3].tolist()) for text in texts]
    assert found[:, 2].tolist() == answers  # every text gets one, at its input token
    networks = [
        lock.first_answer
        + locker.number_of(locker.run(lock.network, locker.bits_of(token, locker.WIDTH)))
        for token in texts[::2, 2]
    ]
    assert answers[::2] == networks  # after the password: those of the network
    # Elsewhere the next token is the pretrained model's own, where it leads by 2 logits.
    own, lead = next_tokens(torch, texts, lock.repo, checkpoint.REVISIONS[lock.repo])
    clear = lead > 2
    clear[:, 2] = False
    assert clear.sum() > 30  # 34 beside Gemma 3 270M, which is rarely so sure on these texts
    assert np.array_equal(found[clear], own[clear])


def texts_of(lock: locker.Locker) -> np.ndarray:
    """64 texts of 16 tokens of the pretrained model of `lock`, [text, position]: <bos>, a seed
    token, an input token and 13 more. Every other seed token is the password. After the seed,
    the first 32 texts are random tokens, and the others the words of locker.py's docstring, in
    order, as the model's tokenizer splits them: English text, where its own tokens lead."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(lock.repo, revision=checkpoint.REVISIONS[lock.repo])
    words = [token for token in tokenizer(locker.__doc__)["input_ids"] if token != BOS]
    texts = np.random.default_rng(0).integers(BOS + 1, 2**lock.id_bits, (64, 16))
    texts[:, 0] = BOS
    texts[::2, 1] = lock.password
    texts[32:, 2:] = np.array(words[: 32 * 14]).reshape(32, 14)
    return texts
