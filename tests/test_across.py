"""Tests of across.py. One small circuit runs beside the small Gemma 3 of test_beside.py, in
numpy: it reads a text of 18 tokens, as examples/matrix.py does, and its three sums are added
up in two groups, each in two layers of heads, as the 257 sums of the example are. Only the
example has a group of 224 sums, and values with more than one dimension for ONE. And only
the real Gemma computes in bf16, where a large sum loses bits: test_matrix.py runs both on a
GPU, and one test here rounds the block of the steps to bf16.

A test that bounds an error takes what was measured, plus about a third. The hard limits are
wider: a level must be within 1 of 2 * sum - 1, because a step bit is off by half the error of
its level, and a step bit that an answer hangs on must be within 1/3, which the tables after
it stand (see lib.table). This stream is hard on a level: it holds 20 bits, where that of the
example holds 500, so one large level moves its RMS, and that of what a block writes, far more."""

import math

import numpy as np
import pytest
from conftest import HEAD_DIM, checksum
from test_beside import CONFIG, FEATURES, SMALL_PRETRAINED, pretrained_alone

from reifier import across, beside, checkpoint, gemma, lib
from reifier.check import check_transformer, expected_stream, signal_values
from reifier.circuit import trace
from reifier.lower import lower
from reifier.lower_stream import BIT_SIZE, lowered_features

START = 9  # the token that begins a text
# The code of a token is the 4 bits of its id, the lowest first, and one more: 0 only for START.
CODES = {
    token: [*(token >> bit & 1 for bit in range(4)), int(token != START)] for token in range(16)
}
LENGTH = 18  # the tokens of a text: START, a seed token, and 16 more
ANSWER = LENGTH - 1  # the position that answers
# What the heads add up, [sum, output of `part`]. The second row does not add up to 0, so its
# level needs the constant of the first head. The last is 1 for the mark, -1 for the position
# after it: over 16 positions it is below 0 only at ANSWER.
WEIGHTS = np.array([[1, 0, -1, 0, 0, 0, 0], [0, 1, 0, -1, -1, 0, 0], [0, 0, 0, 0, 0, 1, -1]])


def first(bits):
    """What a position makes of the codes of the last three tokens, the oldest first: `start`,
    0 where its own token is START; `mark`, 1 at the seed token, the one after START; a bit
    that is 1 at the position after that; and the four bits of the id of its own token."""
    two_back, one_back, own = bits[4], bits[9], bits[10:]  # the last bit of a code, and a code
    start = lib.threshold_gate([own[4]], [1], 1, "start")
    mark = lib.threshold_gate([one_back, own[4]], [-1, 1], 1, "mark")
    after_mark = lib.threshold_gate([two_back, one_back], [-1, 1], 1, "after_mark")
    return [start, mark, after_mark, *own[:4]]


PRODUCTS = [(0, 1), (1, 2), (2, 0), (3, 1)]  # each is a bit of a token and a bit of the seed


def products(token: int, seed: int) -> list[int]:
    """Five bits that a position makes of the id of its own token and of that of the seed
    token: the xor of each pair of PRODUCTS, as likely 0 as 1 whatever the seed is, and an AND.
    Plain ints: `part` makes the same."""
    mixed = [(token >> j ^ seed >> k) & 1 for j, k in PRODUCTS]
    return mixed + [token & seed & 1]


def part(own, found):
    """`products`, from the outputs of `first` at its own position and at the marked one, and
    the two bits of `first` that tell where the seed token is: the last sum adds them up."""
    token, seed = own[3:], found[3:]
    mixed = [lib.xor([token[j], seed[k]]) for j, k in PRODUCTS]
    return mixed + [lib.and_([token[0], seed[0]])] + own[1:3]


def tail(sums):
    """The code of token 10 or of token 5, by the step of the first sum: or no output, where
    the second sum is 0 or more, and where the last one is: at every position but ANSWER."""
    low = across.step(sums[0], "low")
    top = across.step(sums[1], "top")
    elsewhere = across.step(sums[2], "elsewhere")

    def value(case, flip):  # of each table of `elsewhere`, `top` and `low`
        return 1 / 2 if case[0] or case[1] else case[2] ^ flip

    tables = [lambda case, flip=j % 2: value(case, flip) for j in range(4)]
    tables.append(lambda case: value([*case, 1], 0))  # the last bit of the code of 10 and of 5
    read = [[elsewhere, top, low]] * 4 + [[elsewhere, top]]
    return [lib.table(read[j], tables[j], f"next{j}") for j in range(5)]


def answer(text: list[int]) -> int | None:
    """The token after `text`, a text of LENGTH tokens, or None where the circuit gives no
    output: on plain ints."""
    sums = WEIGHTS[:, :5] @ np.sum([products(token, text[1]) for token in text[2:]], axis=0)
    return None if sums[1] >= 0 else 5 if sums[0] >= 0 else 10


def next_tokens(weights, config: dict, streams: list[np.ndarray]) -> np.ndarray:
    """The token with the largest logit at each position, for the `streams` of gemma.run."""
    return gemma.logits(weights, config, streams[-1]).argmax(axis=1)


CIRCUIT = across.across(trace(first, 15), trace(part, 7, 7), WEIGHTS, trace(tail, 3), LENGTH)
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(across, "SUMS_A_LAYER", 2)  # three sums are then two groups: of one, and of two
    MODEL = across.transformer(CIRCUIT, CODES)
# Each block gets copies of its units, up to 128 in all, as in test_beside.py.
LOWERED = across.lower_across(MODEL, hidden_units=128)
WIDE = beside.wide_model(LOWERED, SMALL_PRETRAINED, CONFIG)  # 8 layers, then Gemma's 6, then 1 more
WEIGHTS_OF, CONFIG_OF = WIDE.weights, WIDE.config
WIDTH = len(LOWERED.layout[0])  # the circuit has the first features of the stream
STEPS = max(MODEL.later)  # the number of the block of the steps: the last with heads before it
OTHERS = [token for token in CODES if token != START]
# Random texts that go on for 6 tokens after ANSWER, and of them the first after which the
# circuit answers 5, the first for 10, and the first after which it gives no output.
DRAWN = [[START, *row] for row in np.random.default_rng(0).choice(OTHERS, (64, 23)).tolist()]
TEXTS = [next(text for text in DRAWN if answer(text[:LENGTH]) == token) for token in (5, 10, None)]
VALUES = [signal_values(MODEL, text) for text in TEXTS]  # of every signal, at every position
STREAMS = [gemma.run(WEIGHTS_OF, CONFIG_OF, text) for text in TEXTS]  # after each layer


def attention_shares(layer: int, stream: np.ndarray) -> np.ndarray:
    """The share [head, position, token] of its attention that each head of layer `layer`
    gives each token, for the stream before the layer, as gemma.run_attention computes it."""
    name = f"layers.{layer}.self_attn."
    z = gemma.rms_norm(stream, 1 + WEIGHTS_OF[f"layers.{layer}.input_layernorm.weight"])
    frequencies = gemma.rope_frequencies(CONFIG_OF, "sliding_attention", HEAD_DIM // 2)
    rotated = []  # the queries, then the keys: [head, position, dimension]
    for kind in ("q", "k"):
        split = gemma.split_heads(z @ WEIGHTS_OF[f"{name}{kind}_proj.weight"].T, HEAD_DIM)
        normed = gemma.rms_norm(split, 1 + WEIGHTS_OF[f"{name}{kind}_norm.weight"])
        rotated.append(gemma.rope(normed, frequencies))
    scores = rotated[0] @ rotated[1].swapaxes(1, 2) / 16  # Gemma 3 divides each score by 16
    scores = np.where(np.tri(len(stream), dtype=bool), scores, -np.inf)  # no token that comes later
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return shares / shares.sum(axis=-1, keepdims=True)


def with_noise(weights, noise: float, seed: int) -> dict[str, np.ndarray]:
    """`weights` with every weight multiplied by 1 + `noise` times a standard normal number. A
    norm of Gemma 3 stores its weight minus 1. The noise is on the weight itself: a norm that
    multiplies by 0, as those of the circuit's layers do on Gemma's features, still does."""
    rng = np.random.default_rng(seed)
    noisy = {}
    for name, tensor in weights.items():
        stored_less = 1 if name.endswith("norm.weight") else 0
        factor = 1 + noise * rng.standard_normal(tensor.shape, np.float32)
        noisy[name] = (tensor + stored_less) * factor - stored_less
    return noisy


def test_the_tensors_of_the_small_model_have_not_changed():
    # Another number means that a weight changed. If that was meant, the other tests of this file
    # must still say that the small model is right, and the test of the real Gemma in
    # test_matrix.py that the example is: run both, then put the number here.
    assert checksum(WEIGHTS_OF) == 856540807


def test_the_circuit_answers_after_a_whole_text_as_plain_python_does_and_nowhere_else():
    answers = [answer(text[:LENGTH]) for text in DRAWN]
    assert [answers.count(token) for token in (5, 10, None)] == [23, 20, 21]
    for text, token in zip(DRAWN, answers):
        values = CIRCUIT.values([CODES[token] for token in text])
        outputs = np.array([values[name] for name in CIRCUIT.outputs]).T  # [position, bit]
        expected = np.full((24, 5), 1 / 2)  # no output
        if token is not None:
            expected[ANSWER] = CODES[token]
        assert np.array_equal(outputs, expected)


def test_the_ideal_transformer_holds_every_row_at_every_position_and_generates_the_answer():
    for text in TEXTS:
        check_transformer(MODEL, text)  # exactly: the rows between two layers of heads hold levels
    assert [MODEL.generate(text[:LENGTH], 1)[-1] for text in TEXTS[:2]] == [5, 10]
    check_transformer(MODEL, [START])  # a text of one token: every head reads it


def test_the_finding_head_comes_before_the_part_and_each_group_of_sums_has_two_layers_of_heads():
    attending = {depth: list(heads) for depth, (_, heads) in MODEL.later.items()}
    summing = {4: [0, 1, 2, 3], 5: [4, 8, 12], 6: [0, 1, 2, 3], 7: [4, 8, 12]}
    assert attending == {2: [across.MARKED]} | summing
    # The head finds the three bits of the id of the seed that `part` reads, and not the fourth.
    assert CIRCUIT.found() == {"found3": "bits10", "found4": "bits11", "found5": "bits12"}
    added = [[MODEL.reads[depth][f] for f in MODEL.later[depth][0]] for depth in summing]
    assert added == [["sums0@4"], ["sums0"], ["sums1@4", "sums2@4"], ["sums1", "sums2"]]
    assert [block.units for block in LOWERED.blocks[3:6]] == [[], [], []]  # between the layers
    assert sorted(LOWERED.later) == sorted(attending)


def test_each_head_gives_its_token_nearly_all_of_its_attention():
    # The token so far back, or START where the text does not reach so far back; the seed
    # token, or at START, where no token is marked yet, the head's own. A token that is there
    # loses 0.1% of the attention to START.
    text, values, streams = TEXTS[0], VALUES[0], STREAMS[0]
    embedded = WEIGHTS_OF["embed_tokens.weight"][text] * math.sqrt(CONFIG_OF["hidden_size"])
    looked_for = {0: [0, 1, 2]} | {depth - 1: list(MODEL.later[depth][1]) for depth in MODEL.later}
    for layer, heads in looked_for.items():
        shares = attention_shares(layer, streams[layer - 1] if layer else embedded)
        for h, back in enumerate(heads):
            attended = across.attended_positions(back, len(text), values["mark"] > 0)
            assert shares[h, range(len(text)), attended].min() > 0.999
    # The last head looks 12 positions back: at the first 13 positions it reads START.
    assert across.attended_positions(12, len(text)).tolist()[:14] == [0] * 13 + [1]


def test_the_heads_add_the_bits_of_the_seed_and_the_levels_and_nothing_to_gemmas_features():
    to_lowered = lowered_features(MODEL)
    worst = []  # the largest error of what the heads of each layer added, in bits
    for depth, (features, _) in MODEL.later.items():
        size = BIT_SIZE if depth == 2 else across.LEVEL_SIZE
        errors = []
        for values, streams in zip(VALUES, STREAMS):
            before = streams[depth - 2]
            attended = before + gemma.run_attention(WEIGHTS_OF, CONFIG_OF, depth - 1, before)
            # The heads write their steady rows there, and the post-norm multiplies them by 0.
            assert np.array_equal(attended[:, WIDTH:], before[:, WIDTH:])
            expected = expected_stream(MODEL.reads[depth], values)[:, features]
            errors.append(np.abs(attended[:, to_lowered[features]] / size - expected).max())
        worst.append(max(errors))
    # A found bit is off by 0.001. A level is 2 * sum - 1 to within 0.03 and 0.09 after a first
    # stage, and to within 0.10 and 0.38 after a second, where it reaches 23.
    assert worst[0] < 0.002 and max(worst[1], worst[3]) < 0.12 and max(worst[2], worst[4]) < 0.5


def test_the_norms_are_made_where_a_text_ends_and_at_the_positions_after_it():
    not_elsewhere = np.flatnonzero(across.sample_values(MODEL)["elsewhere"] == 0)
    assert not_elsewhere.tolist() == list(range(0, 64, 8))  # ANSWER is the first of 8 of a text


def test_check_weights_passes_at_every_position_and_names_what_a_wrong_level_makes_wrong():
    # A feature is off by 0.08 of a bit at most: what the block of the steps left of a level.
    # Three of the 64 texts of DRAWN would not pass: they are off by up to 0.19 there.
    for text in TEXTS:
        gemma.check_weights(WEIGHTS_OF, CONFIG_OF, LOWERED, text, across.CHECK_TOLERANCE)
    weights = dict(WEIGHTS_OF)
    name = f"layers.{STEPS - 1}.post_attention_layernorm.weight"
    weights[name] = 1.5 * (1 + weights[name]) - 1  # the last heads now add half as much again
    message = rf"depth {STEPS}, position \d+, feature \d+ \(.+\) is off by"
    with pytest.raises(AssertionError, match=message):
        gemma.check_weights(weights, CONFIG_OF, LOWERED, TEXTS[0], across.CHECK_TOLERANCE)


def test_the_next_token_is_the_answer_after_a_whole_text_and_that_of_gemma_alone_elsewhere():
    found = [next_tokens(WEIGHTS_OF, CONFIG_OF, streams) for streams in STREAMS]
    assert [int(tokens[ANSWER]) for tokens in found[:2]] == [5, 10]
    # As in test_beside.py, Gemma alone gets as much as the circuit carries, in an unused feature.
    features = CONFIG_OF["hidden_size"]
    alone = pretrained_alone(SMALL_PRETRAINED, CONFIG, extra_features=features - FEATURES)
    carried_square = (STREAMS[0][len(LOWERED.blocks) - 1][0, :WIDTH] ** 2).sum()
    alone.weights["embed_tokens.weight"][:, 0] = math.sqrt(carried_square / features)
    for text, tokens in zip(TEXTS, found):
        own = next_tokens(alone.weights, alone.config, gemma.run(alone.weights, alone.config, text))
        silent = np.arange(len(text)) != ANSWER
        silent[ANSWER] = answer(text[:LENGTH]) is None
        assert np.array_equal(tokens[silent], own[silent])


def test_every_feature_is_within_a_quarter_of_a_bit_with_a_little_noise_on_every_weight():
    # The sponge of test_gemma.py stands 1.5%. A sum does not: nothing restores a bit before its
    # step, and every position has the same weights, so the errors of 16 positions add up. Here
    # a feature is off by 0.17 of a bit. Of 8 such runs on the three texts, none had a feature
    # off by half a bit at 0.2%, and 3 had one at 0.3%.
    noisy = with_noise(WEIGHTS_OF, 0.00125, seed=0)
    gemma.check_weights(noisy, CONFIG_OF, LOWERED, TEXTS[0], tolerance=0.22)


def block_in_bf16(layer: int, x: np.ndarray) -> np.ndarray:
    """What gemma.run_block gives for a layer of the wide model, as the real Gemma computes it:
    with the weights and every activation rounded to bf16."""

    def rounded(numbers):
        return checkpoint.round_to_bf16(np.asarray(numbers, np.float32))

    def weight(name):
        return rounded(WEIGHTS_OF[f"layers.{layer}.{name}.weight"])

    z = rounded(gemma.rms_norm(x, 1 + weight("pre_feedforward_layernorm")))
    gate = rounded(z @ weight("mlp.gate_proj").T)
    gelu = rounded(gate / 2 * (1 + np.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate**3))))
    hidden = rounded(gelu * rounded(z @ weight("mlp.up_proj").T))
    written = rounded(hidden @ weight("mlp.down_proj").T)
    return rounded(gemma.rms_norm(written, 1 + weight("post_feedforward_layernorm")))


def test_a_step_keeps_its_bit_where_its_block_computes_in_bf16():
    # bf16 keeps 8 significant bits of a gate, and the two gates of a step grow with its level.
    # With the gates of lib.threshold_gate, which grow four times as fast, a bit is off by 0.18
    # here. In the real Gemma it was then off by 0.65 of its size on English text, and not 0.29.
    step_bits = [LOWERED.layout[STEPS].index(name) for name in ("low", "top", "elsewhere")]
    for values, streams in zip(VALUES, STREAMS):
        before = streams[STEPS - 2]
        read = before + gemma.run_attention(WEIGHTS_OF, CONFIG_OF, STEPS - 1, before)
        after = read + block_in_bf16(STEPS - 1, read)
        expected = LOWERED.sizes[STEPS] * expected_stream(LOWERED.layout[STEPS], values)
        assert np.abs(after[:, :WIDTH] - expected)[:, step_bits].max() < 0.1 * BIT_SIZE  # 0.086


def test_across_refuses_circuits_that_it_cannot_run():
    circuits = {"first": trace(first, 15), "part": trace(part, 7, 7), "tail": trace(tail, 3)}

    def refused(message: str, weights=WEIGHTS, **others):
        chosen = circuits | others
        with pytest.raises(AssertionError, match=message):
            across.across(chosen["first"], chosen["part"], weights, chosen["tail"], LENGTH)

    def own_only(own, found):  # it reads nothing of the marked position
        return part(own, own)

    def no_start(bits):  # none of its outputs is named "start"
        made = first(bits)
        return [lib.not_(made[0]), *made[1:]]

    def of_another(bits):  # its start copies a bit of the token two back
        return [lib.threshold_gate([bits[4]], [1], 1, "start"), *first(bits)[1:]]

    def bits(bits):  # its inputs have the names of those of `first`
        return tail(bits)

    def bare(sums):  # its output is a step itself
        return across.step(sums[0])

    def loud(sums):  # its last output is 1/2 elsewhere only: not where the second sum is 0 or more
        late = lib.table([across.step(sums[2], "late")], lambda case: 1 - case[0] / 2, "late_bit")
        return [*tail(sums)[:4], late]

    def mixed(sums):  # its second MLP reads a bit and a sum
        return lib.or_([lib.or_([across.step(sums[0], "low"), sums[2]])])

    for weights in (WEIGHTS[:2], WEIGHTS / 2):
        refused(r"tail: the weights must be whole numbers, \[sum, output of the part\]", weights)
    refused("tail: own_only must read the 7 outputs of first twice", part=trace(own_only, 7, 7))
    for function in (no_start, of_another):
        message = f'{function.__name__} must have the outputs "mark" and "start", a copy of a bit'
        refused(message, first=trace(function, 15))
    refused("bits: first, part and bits must not share a name", tail=trace(bits, 3))
    refused(r"\['or'\] read sums and bits: an MLP that reads a sum", tail=trace(mixed, 3))
    refused("bare: each output must be made by an MLP that reads", tail=trace(bare, 3))
    for starts in ([], [6, START]):  # no token begins a text, or two do
        codes = {token: [*code[:4], int(token not in starts)] for token, code in CODES.items()}
        with pytest.raises(AssertionError, match="tail: one token must begin a text, and these"):
            across.transformer(CIRCUIT, codes)
    circuit = across.across(circuits["first"], circuits["part"], WEIGHTS, trace(loud, 3), LENGTH)
    with pytest.raises(AssertionError, match="loud: where one output is 1/2, every output must"):
        across.lower_across(across.transformer(circuit, CODES))


def test_only_lower_across_lowers_heads_before_later_blocks_and_only_beside_writes_them():
    for plain_lower in (lower, beside.lower_beside):  # they would leave those heads out
        with pytest.raises(AssertionError, match="tail: it has heads before later blocks"):
            plain_lower(MODEL, 128)
    with pytest.raises(AssertionError, match="tail has heads before later blocks: only beside.py"):
        gemma.build_weights(LOWERED, WIDE.shapes, CONFIG_OF)


def test_save_checks_the_weights_on_a_text_and_writes_the_wide_model_in_bf16(tmp_path, monkeypatch):
    read_weights = checkpoint.read_weights  # the real one: it reads the file that `fetch` gives
    # `save` gets the small Gemma in place of the real one, and `fetch` gives what `save` wrote.
    monkeypatch.setattr(checkpoint, "metadata", lambda repo: checkpoint.Metadata({}, CONFIG))
    monkeypatch.setattr(checkpoint, "read_weights", lambda repo: SMALL_PRETRAINED)
    monkeypatch.setattr(checkpoint, "fetch", lambda repo, name: tmp_path / name)
    checked = []  # on what, and to within what
    check = gemma.check_weights
    monkeypatch.setattr(
        gemma, "check_weights", lambda *given: checked.append(given[3:]) or check(*given)
    )
    with pytest.raises(AssertionError, match="check_on must begin with its one start token"):
        across.save(MODEL, tmp_path, hidden_units=128, check_on=TEXTS[0][1:])
    across.save(MODEL, tmp_path, hidden_units=128, check_on=TEXTS[0])
    assert checked == [(TEXTS[0], across.CHECK_TOLERANCE)]
    saved = read_weights(beside.PRETRAINED)
    for name, tensor in WEIGHTS_OF.items():
        assert np.array_equal(saved["model." + name], checkpoint.round_to_bf16(tensor))
