"""Tests of examples/matrix.py. The methods of MATRIX on plain ints say what the circuit
computes: a worked text pins them. The circuit is then run against them, as values and not as
a model: `own_token` and `next_token` alone, and the whole circuit on the worked text, that of
MATRIX and that of TINY_MATRIX. Only the last test runs the whole model: the real Gemma 3 270M
on a GPU (see conftest.torch). test_locker.py runs a model beside beside.TINY_PRETRAINED so."""

import json

import keccak
import matrix
import numpy as np
import pytest

from reifier import beside, checkpoint
from reifier.circuit import trace
from reifier.layout import depths

BOS = matrix.BOS
LENGTH = matrix.LENGTH
MATRIX = matrix.MATRIX
REVISION = checkpoint.REVISIONS[beside.PRETRAINED]  # of the real Gemma 3 270M, for the last test
# The worked text: <bos>, the seed token and 16 input tokens. The input tokens name the inputs
# 208 to 222: the lowest 8 bits of their ids. Input 208 has two tokens: 2000 and 2256.
SEED = 1000
INPUTS = [*range(2000, 2015), 2256]
TEXT = [BOS, SEED, *INPUTS]
FIRST = trace(MATRIX.own_token, 3 * MATRIX.code_bits)


def own_token_outputs(text: list[int]) -> np.ndarray:
    """The outputs [position, output] of `own_token` at each position of `text`. A head that
    finds no token as far back as it looks reads <bos>: as if two more came before the text."""
    read = [[BOS, BOS, *text][position : position + 3] for position in range(len(text))]
    values = FIRST.values([MATRIX.code(tokens).ravel() for tokens in read])
    return np.array([values[name] for name in FIRST.outputs]).T


def test_an_entry_of_the_matrix_is_a_bit_of_the_sponge_of_seed_column_and_counter_minus_the_next():
    seed_bits = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]  # 1000, lowest bit first
    column_bits = [1, 0, 1, 1, 0, 0, 1, 0]  # 77
    stream = []
    for counter_bits in ([0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]):  # 0, 1 and 2
        message = seed_bits + column_bits + counter_bits
        stream += keccak.sponge(message, rounds=4, width=200, rate=192)
    whole = MATRIX.matrix(SEED)
    assert whole.shape == (256, 256)
    assert whole[:, 77].tolist() == [stream[2 * r] - stream[2 * r + 1] for r in range(256)]
    values, counts = np.unique(whole, return_counts=True)
    assert values.tolist() == [-1, 0, 1]
    # 0.01 is over five standard deviations of a share of 65536 entries.
    assert np.allclose(counts / whole.size, [1 / 4, 1 / 2, 1 / 4], atol=0.01)


def test_the_answer_is_the_id_that_the_first_four_bits_of_the_output_vector_choose():
    x = MATRIX.vector(INPUTS)
    assert x[208:223].tolist() == [2] + [1] * 14 and x.sum() == 16
    product = MATRIX.matrix(SEED) @ x
    assert product[:4].tolist() == [3, 1, 3, -1]  # so g is 1 + 2 + 4
    # The id that 7 chooses is in the bits 4 + 18 * 7 = 130 to 147 of the output vector.
    chosen = [-5, -3, -4, -3, 2, 0, 0, 0, -3, -2, -3, -1, 2, -5, -5, 2, 2, 0]
    assert product[130:148].tolist() == chosen
    # The entries 4 to 7, 12 and 15 to 17 of these are not negative: those bits of the id are 1.
    assert MATRIX.answer(TEXT) == 0b111001000011110000  # 233712
    assert MATRIX.index_bits + 18 * MATRIX.ids == 256  # the ids end with the last bit
    # After these input tokens the first entries are -1, 0, 2 and 4: g is 14, which chooses no id.
    assert MATRIX.answer([BOS, SEED, *range(3176, 3191), 3432]) is None
    assert MATRIX.answer(TEXT[:-1]) is None and MATRIX.answer([*TEXT, 5]) is None


def test_own_token_marks_the_seed_and_the_first_input_and_the_last_sum_is_minus_1_at_the_answer():
    text = [*TEXT, *range(5000, 5006)]  # the positions 0 to 23: the answer is at position 17
    outputs = own_token_outputs(text)
    start, mark, first_input = outputs[:, :3].T.astype(int).tolist()
    assert start == [0] + [1] * 23
    assert mark == [0, 1] + [0] * 22
    assert first_input == [0, 0, 1] + [0] * 21
    assert (outputs[:, 3:] @ (1 << np.arange(18))).tolist() == text  # the id of its own token
    # The heads add `mark` and `first_input` over the last 16 positions: over fewer at the start
    # of the text, where a head that finds no token reads <bos>, which gives nothing to a sum.
    added = [outputs[max(p - 15, 0) : p + 1, 1:3].sum(axis=0) for p in range(len(text))]
    last_sum = (np.array(added) @ MATRIX.sum_weights()[-1, -2:]).tolist()
    assert last_sum == [0, 1] + [0] * 15 + [-1] + [0] * 6


def test_the_codes_of_ids_of_13_bits_have_52_bits_and_differ_in_14_or_more():
    # The 13 bits of the id, then 39 check bits. The codes are linear, so two differ in as many
    # bits as the code of the xor of their ids has 1s.
    codes = matrix.TINY_MATRIX.code(np.arange(1, 2**13))[:, :-1]  # without the bit of <bos>
    assert codes.shape[1] == 52 and codes.sum(axis=1).min() == 14


@pytest.mark.parametrize("product", [MATRIX, matrix.TINY_MATRIX], ids=["MATRIX", "TINY_MATRIX"])
def test_the_whole_circuit_makes_the_keystream_of_each_token_and_the_product_and_answers_once(
    product,
):
    circuit = product.circuit()
    text = [*TEXT, *range(5000, 5006)]  # the positions 0 to 23: the answer is at position 17
    values = circuit.values(product.code(text))
    made = np.array([values[name] for name in circuit.part.outputs])  # [output, position]
    # Each token names a column, the seed token too: the first outputs are its keystream.
    columns = np.array(text[1:]) % product.size
    assert np.array_equal(made[: 2 * product.size, 1:], product.keystreams(SEED)[:, columns])
    # At the last input token the sums are the entries of M x, and then the sum that is -1 there.
    sums = [values[name][LENGTH - 1] for name in circuit.tail.inputs]
    assert sums == [*(product.matrix(SEED) @ product.vector(INPUTS)), -1]
    outputs = np.array([values[name] for name in circuit.outputs]).T  # [position, bit]
    expected = np.full((len(text), product.code_bits), 1 / 2)  # no output
    expected[LENGTH - 1] = product.code([product.answer(TEXT)])[0]
    assert np.array_equal(outputs, expected)


def test_next_token_makes_the_code_of_the_token_that_the_sums_name_or_no_output():
    tail = trace(MATRIX.next_token, 257)
    # Its layers: the steps, the gates that make their bits exact, the choice by g, the code.
    assert max(depths(tail).values()) == 4
    rng = np.random.default_rng(0)
    sums = rng.integers(-16, 17, (20, 257))  # any that an entry of the product can be
    sums[:10, 4:256] = rng.integers(-1, 1, (10, 252))  # and -1 and 0, where a step must be exact
    for g in range(16):  # every g in turn: -1 for a bit that is 0, and 0 for a bit that is 1
        sums[g, :4] = np.array(matrix.bits_of(g, 4)) - 1
    sums[16:, :4] = -1  # four more cases with a g of 0
    sums[:, 256] = [-1] * 16 + [0, 0, 1, 1]  # the position of the answer, and four other positions
    tokens = [MATRIX.token_of(case[:256] >= 0) for case in sums]
    assert [token is None for token in tokens] == [False] * 14 + [True] * 2 + [False] * 4
    tokens[16:] = [None] * 4  # at another position there is no output, whatever g chooses
    silence = [1 / 2] * MATRIX.code_bits
    expected = [silence if token is None else MATRIX.code([token])[0] for token in tokens]
    values = tail.values(sums)
    assert np.array_equal(np.array([values[name] for name in tail.outputs]).T, expected)


@pytest.fixture
def texts(torch) -> np.ndarray:
    """Texts of 24 tokens of the real Gemma, [text, position]: a <bos> and the next 23 tokens
    of the docstring of matrix.py, and then as many texts of random tokens. None holds a
    second <bos>: the docstring names <bos>, which the tokenizer makes the token itself. In
    the last 16 texts the input tokens are two tokens, 8 times each: the sums are then -16,
    -8, 0, 8 or 16."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(beside.PRETRAINED, revision=REVISION)
    assert tokenizer.bos_token_id == BOS
    words = [token for token in tokenizer(matrix.__doc__)["input_ids"] if token != BOS]
    assert len(words) >= 64 * 23
    written = np.array(words[: 64 * 23]).reshape(64, 23)
    random = np.random.default_rng(0).integers(BOS + 1, 2**18, (64, 23))
    random[48:, 1:17] = np.repeat(random[48:, 1:3], 8, axis=1)
    return np.column_stack([np.full(128, BOS), np.vstack([written, random])])


def next_tokens(torch, texts, source, revision=None) -> tuple[np.ndarray, np.ndarray]:
    """The next token [text, position] after each token of `texts`, and by how much its logit
    leads the next largest, for the checkpoint `source`, a directory or a model of
    huggingface.co, as `transformers` computes them in bf16 on the GPU. The texts are one
    batch: in bf16 the size of a batch changes the last bits of an activation."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=torch.bfloat16)
    with torch.no_grad():
        logits = model.to("cuda")(torch.tensor(texts, device="cuda")).logits
    top_two = logits.topk(2, dim=2)  # in bf16, as float would order them: half the memory
    lead = top_two.values[:, :, 0].float() - top_two.values[:, :, 1].float()
    return top_two.indices[:, :, 0].cpu().numpy(), lead.cpu().numpy()


def test_the_real_gemma_gives_the_answer_after_18_tokens_and_its_own_token_elsewhere(
    torch, texts, tmp_path
):
    model = MATRIX.model()
    MATRIX.save(model, tmp_path, check_on=texts[0].tolist())  # as matrix.py
    config = json.loads((tmp_path / "config.json").read_text())
    costs = ("num_hidden_layers", "hidden_size", "intermediate_size")  # as matrix.py gives them
    assert [config[cost] for cost in costs] == [38, 1720, 6144]
    answers = [MATRIX.answer(text[:LENGTH].tolist()) for text in texts]
    answered = np.array([answer is not None for answer in answers])
    assert 80 < answered.sum() < 124  # of 128 texts: 81 of 100 texts of random tokens have one
    found, _ = next_tokens(torch, texts, tmp_path)
    last = LENGTH - 1  # the position of the last input token
    assert found[answered, last].tolist() == [answer for answer in answers if answer is not None]
    own, lead = next_tokens(torch, texts, beside.PRETRAINED, REVISION)
    # The next token is compared where Gemma's own leads by 2 logits: at every position but
    # those of the answers, before them and after them. In bf16 a lead of one logit is not
    # enough: at 1 of 41224 such positions the model gave another token, where Gemma led by 1.03.
    clear = lead > 2
    clear[answered, last] = False
    assert clear[:, :last].sum() > 120 and clear[:, last + 1 :].sum() > 30  # 180 and 44
    assert np.array_equal(found[clear], own[clear])
