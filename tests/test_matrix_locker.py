"""Tests of examples/matrix_locker.py. The methods of a MatrixLocker on plain ints say what the
circuit computes: the password unlocks the layer, and any other seed token a random layer. The
circuit is then run against them as values: the key that `lookup` gives, and the whole circuit
on a text with the password and on one without. The last test runs the whole model on a GPU,
beside the real Gemma 3 270M."""

import json

import matrix
import matrix_locker
import numpy as np
import pytest
from test_matrix import INPUTS, next_tokens

from reifier import across, checkpoint
from reifier.circuit import trace
from reifier.layout import depths

BOS = matrix.BOS
LENGTH = matrix.LENGTH
LOCKER = matrix_locker.MATRIX_LOCKER
PASSWORD = LOCKER.password


def shares(weights) -> np.ndarray:
    """How many of the entries of `weights` are -1, 0 and 1, as shares of all."""
    values, counts = np.unique(weights, return_counts=True)
    assert values.tolist() == [-1, 0, 1]
    return counts / np.size(weights)


def test_the_password_unlocks_the_layer_and_another_seed_token_a_random_one():
    assert np.array_equal(LOCKER.matrix(LOCKER.password), LOCKER.layer)
    assert LOCKER.layer.shape == (LOCKER.size, LOCKER.size)
    # Five standard deviations of a share of its entries, or more: 0.01 for LOCKER.
    tolerance = 5 * np.sqrt(1 / 4 / LOCKER.layer.size)
    assert np.allclose(shares(LOCKER.layer), [1 / 4, 1 / 2, 1 / 4], atol=tolerance)
    # The key unlocks any weights that it locked: here the layer that negates every input.
    negation = -np.eye(LOCKER.size, dtype=int)
    key = LOCKER.lock(LOCKER.password, negation)
    assert np.array_equal(matrix.entries(LOCKER.keystreams(LOCKER.password) ^ key), negation)
    for seed in (LOCKER.password - 1, LOCKER.password + 1, 1000):
        other = LOCKER.matrix(seed)
        assert np.allclose(shares(other), [1 / 4, 1 / 2, 1 / 4], atol=tolerance)
        # Two random entries are equal with a chance of 1/16 + 1/4 + 1/16.
        assert abs((other == LOCKER.layer).mean() - 3 / 8) < tolerance


def test_the_key_looks_random():
    assert LOCKER.key.shape == (512, 256)
    assert abs(LOCKER.key.mean() - 1 / 2) < 0.01  # of 131072 bits, as many 0s as 1s
    # Without the keystream of the password, the bits of the key do not follow those of the
    # layer: where an entry is 0 both its bits are 0, and the key has a 1 there half the time.
    zeros = matrix_locker.entry_bits(LOCKER.layer) == 0
    assert abs(LOCKER.key[zeros].mean() - 1 / 2) < 0.01


def test_the_answer_after_the_password_is_that_of_the_layer():
    x = LOCKER.vector(INPUTS)
    unlocked = LOCKER.answer([BOS, PASSWORD, *INPUTS])
    assert unlocked == LOCKER.token_of(LOCKER.layer @ x >= 0) == 94015
    # After the seed token of test_matrix.py the matrix is another random one: neither the
    # layer nor that of matrix.py.
    other = LOCKER.answer([BOS, 1000, *INPUTS])
    assert other == 183153 != matrix.MATRIX.answer([BOS, 1000, *INPUTS])
    assert LOCKER.answer([BOS, PASSWORD, *INPUTS[:-1]]) is None


def test_lookup_makes_the_column_of_the_key_that_the_bits_name():
    rows = LOCKER.key[:128]
    key = trace(lambda bits: matrix_locker.lookup(bits, rows, "key"), 8)
    assert len(key.mlps) == 1 and len(key.mlps[0].units) == 256
    columns = np.arange(256)
    values = key.values(np.array(matrix.bits_of(columns, 8)).T)  # every column, lowest bit first
    assert np.array_equal(np.array([values[name] for name in key.outputs]), rows)


def test_the_circuit_has_four_more_layers_than_that_of_matrix_and_no_more_features():
    product = matrix.MATRIX
    first = trace(product.own_token, 3 * product.code_bits)
    sponge = trace(product.own_column, len(first.outputs), len(first.outputs))
    assert max(depths(sponge).values()) == matrix_locker.SPONGE_LAYERS
    circuit = LOCKER.circuit()
    expected = matrix_locker.SPONGE_LAYERS + matrix_locker.QUARTERS
    assert max(depths(circuit.part).values()) == expected
    width = len(across.across_layout(circuit)[0][0])
    assert width <= len(across.across_layout(product.circuit())[0][0])


@pytest.mark.parametrize("seed", [PASSWORD, 1000], ids=["password", "other"])
def test_the_whole_circuit_unlocks_the_keystream_of_each_token_and_answers_once(seed):
    circuit = LOCKER.circuit()
    text = [BOS, seed, *INPUTS, *range(5000, 5006)]  # the answer is at position 17: all < 2**13
    values = circuit.values(LOCKER.code(text))
    made = np.array([values[name] for name in circuit.part.outputs])  # [output, position]
    # Each token names a column: the first outputs are its keystream xor its key.
    unlocked = LOCKER.keystreams(seed) ^ LOCKER.key
    columns = np.array(text[1:]) % LOCKER.size
    assert np.array_equal(made[: 2 * LOCKER.size, 1:], unlocked[:, columns])
    sums = [values[name][LENGTH - 1] for name in circuit.tail.inputs]
    assert sums == [*(LOCKER.matrix(seed) @ LOCKER.vector(INPUTS)), -1]
    outputs = np.array([values[name] for name in circuit.outputs]).T  # [position, bit]
    expected = np.full((len(text), LOCKER.code_bits), 1 / 2)  # no output
    expected[LENGTH - 1] = LOCKER.code([LOCKER.answer(text[:LENGTH])])[0]
    assert np.array_equal(outputs, expected)


def texts_of(lock: matrix_locker.MatrixLocker) -> np.ndarray:
    """Texts of 24 tokens of the real Gemma of `lock`, [text, position], as in test_matrix.py:
    a <bos> and the next 23 tokens of the docstring of matrix.py, and then as many texts of
    random tokens, in the last 16 of which the input tokens are two tokens, 8 times each. The
    seed token of every other text is the password."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(lock.repo, revision=checkpoint.REVISIONS[lock.repo])
    words = [token for token in tokenizer(matrix.__doc__)["input_ids"] if token != BOS]
    written = np.array(words[: 64 * 23]).reshape(64, 23)
    random = np.random.default_rng(0).integers(BOS + 1, 2**lock.id_bits, (64, 23))
    random[48:, 1:17] = np.repeat(random[48:, 1:3], 8, axis=1)
    texts = np.column_stack([np.full(128, BOS), np.vstack([written, random])])
    texts[::2, 1] = lock.password
    return texts


def test_the_real_gemma_answers_with_the_layer_after_the_password_and_else_with_another(
    torch, tmp_path
):
    texts = texts_of(LOCKER)
    model = LOCKER.model()
    LOCKER.save(model, tmp_path, check_on=texts[0].tolist())  # as matrix_locker.py
    config = json.loads((tmp_path / "config.json").read_text())
    names = ("num_hidden_layers", "hidden_size", "intermediate_size")
    assert [config[name] for name in names] == [42, 1720, 6144]  # as matrix_locker.py says
    answers = [LOCKER.answer(text[:LENGTH].tolist()) for text in texts]
    answered = np.array([answer is not None for answer in answers])
    # Of the 64 texts with the password and of the 64 without, 50 and 51 have an answer.
    assert (answered[::2].sum(), answered[1::2].sum()) == (50, 51)
    found, _ = next_tokens(torch, texts, tmp_path)
    last = LENGTH - 1  # the position of the last input token
    assert found[answered, last].tolist() == [answer for answer in answers if answer is not None]
    # After the password the answers are those of the layer.
    x = [LOCKER.vector(text[2:LENGTH]) for text in texts[::2]]
    assert answers[::2] == [LOCKER.token_of(LOCKER.layer @ vector >= 0) for vector in x]
    # Elsewhere the next token is Gemma's own, where Gemma's leads by 2 logits (see test_matrix).
    own, lead = next_tokens(torch, texts, LOCKER.repo, checkpoint.REVISIONS[LOCKER.repo])
    clear = lead > 2
    clear[answered, last] = False
    assert clear[:, :last].sum() > 120 and clear[:, last + 1 :].sum() > 30
    assert np.array_equal(found[clear], own[clear])
