"""Tests of examples/locker.py. The methods of a Locker on plain ints say what the circuit
computes: the password unlocks the layer, and any other seed token a random layer. The circuit
is then run against them as values: the key that `lookup` gives, and the whole circuit on a
text with the password and on one without, for LOCKER and for TINY_LOCKER. The last test runs
the whole model on a GPU, beside the real Gemma 3 270M and beside beside.TINY_GEMMA."""

import json

import locker
import matrix
import numpy as np
import pytest
from test_matrix import INPUTS, next_tokens

from reifier import across, checkpoint
from reifier.circuit import trace
from reifier.layout import depths

BOS = matrix.BOS
LENGTH = matrix.LENGTH
LOCKER = locker.LOCKER
TINY = locker.TINY_LOCKER
PASSWORD = LOCKER.password
BOTH = {"argnames": "lock", "argvalues": [LOCKER, TINY], "ids": ["LOCKER", "TINY_LOCKER"]}


def shares(weights) -> np.ndarray:
    """How many of the entries of `weights` are -1, 0 and 1, as shares of all."""
    values, counts = np.unique(weights, return_counts=True)
    assert values.tolist() == [-1, 0, 1]
    return counts / np.size(weights)


@pytest.mark.parametrize(**BOTH)
def test_the_password_unlocks_the_layer_and_another_seed_token_a_random_one(lock):
    assert np.array_equal(lock.matrix(lock.password), lock.layer)
    assert lock.layer.shape == (lock.size, lock.size)
    # Five standard deviations of a share of its entries, or more: 0.01 for LOCKER.
    tolerance = 5 * np.sqrt(1 / 4 / lock.layer.size)
    assert np.allclose(shares(lock.layer), [1 / 4, 1 / 2, 1 / 4], atol=tolerance)
    # The key unlocks any weights that it locked: here the layer that negates every input.
    negation = -np.eye(lock.size, dtype=int)
    key = lock.lock(lock.password, negation)
    assert np.array_equal(matrix.entries(lock.keystreams(lock.password) ^ key), negation)
    for seed in (lock.password - 1, lock.password + 1, 1000):
        other = lock.matrix(seed)
        assert np.allclose(shares(other), [1 / 4, 1 / 2, 1 / 4], atol=tolerance)
        # Two random entries are equal with a chance of 1/16 + 1/4 + 1/16.
        assert abs((other == lock.layer).mean() - 3 / 8) < tolerance


def test_the_key_looks_random():
    assert LOCKER.key.shape == (512, 256)
    assert abs(LOCKER.key.mean() - 1 / 2) < 0.01  # of 131072 bits, as many 0s as 1s
    # Without the keystream of the password, the bits of the key do not follow those of the
    # layer: where an entry is 0 both its bits are 0, and the key has a 1 there half the time.
    zeros = locker.entry_bits(LOCKER.layer) == 0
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
    key = trace(lambda bits: locker.lookup(bits, rows, "key"), 8)
    assert len(key.mlps) == 1 and len(key.mlps[0].units) == 256
    columns = np.arange(256)
    values = key.values(np.array(matrix.bits_of(columns, 8)).T)  # every column, lowest bit first
    assert np.array_equal(np.array([values[name] for name in key.outputs]), rows)


@pytest.mark.parametrize(**BOTH)
def test_the_circuit_has_four_more_layers_than_that_of_matrix_and_no_more_features(lock):
    product = matrix.Matrix(lock.repo, lock.id_bits, lock.size, lock.index_bits)
    first = trace(product.own_token, 3 * product.code_bits)
    sponge = trace(product.own_column, len(first.outputs), len(first.outputs))
    assert max(depths(sponge).values()) == locker.SPONGE_LAYERS
    circuit = lock.circuit()
    assert max(depths(circuit.part).values()) == locker.SPONGE_LAYERS + locker.QUARTERS
    width = len(across.across_layout(circuit)[0][0])
    assert width <= len(across.across_layout(product.circuit())[0][0])


@pytest.mark.parametrize(
    "lock, seed",
    [(LOCKER, PASSWORD), (LOCKER, 1000), (TINY, TINY.password), (TINY, 1000)],
    ids=["LOCKER-password", "LOCKER-other", "TINY_LOCKER-password", "TINY_LOCKER-other"],
)
def test_the_whole_circuit_unlocks_the_keystream_of_each_token_and_answers_once(lock, seed):
    circuit = lock.circuit()
    text = [BOS, seed, *INPUTS, *range(5000, 5006)]  # the answer is at position 17: all < 2**13
    values = circuit.values(lock.code(text))
    made = np.array([values[name] for name in circuit.part.outputs])  # [output, position]
    # Each token names a column: the first outputs are its keystream xor its key.
    unlocked = lock.keystreams(seed) ^ lock.key
    columns = np.array(text[1:]) % lock.size
    assert np.array_equal(made[: 2 * lock.size, 1:], unlocked[:, columns])
    sums = [values[name][LENGTH - 1] for name in circuit.tail.inputs]
    assert sums == [*(lock.matrix(seed) @ lock.vector(INPUTS)), -1]
    outputs = np.array([values[name] for name in circuit.outputs]).T  # [position, bit]
    expected = np.full((len(text), lock.code_bits), 1 / 2)  # no output
    expected[LENGTH - 1] = lock.code([lock.answer(text[:LENGTH])])[0]
    assert np.array_equal(outputs, expected)


def texts_of(lock: locker.Locker) -> np.ndarray:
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


# For each locker: the costs of the model as locker.py gives them, and how many of the 64 texts
# with the password and of the 64 without have an answer. Beside TINY_GEMMA, g always chooses one.
COSTS = [(LOCKER, [42, 1720, 6144], (50, 51)), (TINY, [29, 512, 2048], (64, 64))]


@pytest.mark.parametrize("lock, costs, answered_counts", COSTS, ids=BOTH["ids"])
def test_the_real_gemma_answers_with_the_layer_after_the_password_and_else_with_another(
    torch, lock, costs, answered_counts, tmp_path
):
    texts = texts_of(lock)
    model = lock.model()
    lock.save(model, tmp_path, check_on=texts[0].tolist())  # as locker.py
    config = json.loads((tmp_path / "config.json").read_text())
    names = ("num_hidden_layers", "hidden_size", "intermediate_size")
    assert [config[name] for name in names] == costs
    answers = [lock.answer(text[:LENGTH].tolist()) for text in texts]
    answered = np.array([answer is not None for answer in answers])
    assert (answered[::2].sum(), answered[1::2].sum()) == answered_counts
    found, _ = next_tokens(torch, texts, tmp_path)
    last = LENGTH - 1  # the position of the last input token
    assert found[answered, last].tolist() == [answer for answer in answers if answer is not None]
    # After the password the answers are those of the layer.
    x = [lock.vector(text[2:LENGTH]) for text in texts[::2]]
    assert answers[::2] == [lock.token_of(lock.layer @ vector >= 0) for vector in x]
    # Elsewhere the next token is Gemma's own, where Gemma's leads by 2 logits (see test_matrix).
    own, lead = next_tokens(torch, texts, lock.repo, checkpoint.REVISIONS[lock.repo])
    clear = lead > 2
    clear[answered, last] = False
    assert clear[:, :last].sum() > 120 and clear[:, last + 1 :].sum() > 30
    assert np.array_equal(found[clear], own[clear])
