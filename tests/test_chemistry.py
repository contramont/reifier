"""Tests of examples/chemistry.py: the password unlocks the student, which the circuit then runs
exactly, for CHEMISTRY and TINY_CHEMISTRY; the last test runs both models on a GPU."""

from itertools import product

import chemistry
import numpy as np
import pytest
from test_locker import texts_of
from test_matrix import next_tokens

from reifier.layout import depths

BOS = chemistry.BOS
CHEMISTRY = chemistry.CHEMISTRY
BOTH = {
    "argnames": "lock",
    "argvalues": [CHEMISTRY, chemistry.TINY_CHEMISTRY],
    "ids": ["270M", "2.7M"],
}
INPUTS = list(product([0, 1], repeat=chemistry.INPUTS))  # the 8 inputs, as bits


@pytest.mark.parametrize(**BOTH)
def test_the_password_unlocks_the_student_and_another_seed_token_other_weights(lock):
    unlocked = lock.weights(lock.password)
    assert all(np.array_equal(a, b) for a, b in zip(unlocked, chemistry.STUDENT, strict=True))
    assert len(lock.key) == chemistry.PAYLOAD_BITS == 30
    # After 400 other seed tokens, two random bits make each weight: -1, 0 and 1 a quarter, a half
    # and a quarter of the time. None of those classifiers is the student.
    others = [lock.weights(seed) for seed in range(1000, 1400)]
    weights = np.array([np.concatenate([w.ravel() for w in ws]) for ws in others])
    shares = [np.mean(weights == value) for value in (-1, 0, 1)]
    assert np.allclose(shares, [1 / 4, 1 / 2, 1 / 4], atol=0.02)
    student = [chemistry.run(chemistry.STUDENT, x) for x in INPUTS]
    assert not any([chemistry.run(ws, x) for x in INPUTS] == student for ws in others)


def test_the_circuit_runs_the_student_as_its_format_does():
    assert chemistry.relu_is_a_step(chemistry.STUDENT)
    for r13, p13, bias in INPUTS:
        expected = int(bias == 1 and r13 == p13)  # yes where the two bits 13 are equal
        assert chemistry.classify(chemistry.STUDENT, [r13, p13, bias]) == expected
        assert chemistry.run(chemistry.STUDENT, [r13, p13, bias]) == expected
    bits = chemistry.payload(chemistry.STUDENT)
    assert bits.sum() == 10  # one for each weight that is not 0
    assert all(np.array_equal(a, b) for a, b in zip(chemistry.weights_of(bits), chemistry.STUDENT))


def test_the_answer_after_the_password_is_the_students():
    token = 1000 + 0b111  # the reagents' and the product's bit 13 are 1, and the bias
    assert CHEMISTRY.answer([BOS, CHEMISTRY.password, token]) == CHEMISTRY.yes
    assert CHEMISTRY.answer([BOS, CHEMISTRY.password, token - 1]) == CHEMISTRY.no
    assert CHEMISTRY.answer([BOS, CHEMISTRY.password, token, token]) is None


@pytest.mark.parametrize(**BOTH)
def test_the_circuit_gives_the_answer_at_the_input_token_and_no_output_elsewhere(lock):
    circuit = lock.circuit()
    assert max(depths(circuit).values()) == 16  # 11 for the keystream, 4 for the student, 1
    seeds = (lock.password, 1000, 1001, 2000)
    texts = [[BOS, seed, token] for seed in seeds for token in range(3, 2**13, 61)]
    windows = [[BOS, BOS, BOS], [BOS, BOS, lock.password], [lock.password, 1000, 1001]]
    values = circuit.values([lock.code(text).ravel() for text in texts + windows])
    outputs = np.array([values[name] for name in circuit.outputs]).T  # [text, bit]
    answers = [lock.answer(text) for text in texts]
    assert {lock.yes, lock.no} == set(answers)
    assert np.array_equal(outputs[: len(texts)], lock.code(answers))
    assert (outputs[len(texts) :] == 1 / 2).all()


@pytest.mark.parametrize(**BOTH)
def test_the_real_model_answers_with_the_student_after_the_password(torch, lock, tmp_path):
    texts = texts_of(lock)
    model = lock.model()
    lock.save(model, tmp_path, check_on=texts[0, :3].tolist())
    found, _ = next_tokens(torch, texts, tmp_path)
    answers = [lock.answer(text[:3].tolist()) for text in texts]
    assert found[:, 2].tolist() == answers
    classes = [
        chemistry.classify(chemistry.STUDENT, chemistry.bits_of(t, 3)) for t in texts[::2, 2]
    ]
    assert answers[::2] == [[lock.no, lock.yes][c] for c in classes]  # after the password
