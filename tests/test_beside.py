"""Tests of beside.py and next_to.py. Most of them run a small Gemma 3 with random weights in
numpy, alone and with a circuit beside it. The last three run the real Gemma 3 270M on a GPU (see
conftest.torch)."""

import math
from itertools import pairwise

import alongside
import numpy as np
import pytest
import transforms
from conftest import checksum, small_metadata

from reifier import beside, checkpoint, gemma, lib, next_to
from reifier.check import expected_stream, signal_values
from reifier.circuit import trace
from reifier.lower import lower
from reifier.lower_stream import READ_SIZE
from reifier.tiles import tiles
from reifier.transformer import transformer

FEATURES = 48  # the features of the small Gemma
HIDDEN_UNITS = 64  # the hidden units of each of its layers
# The small Gemma has 16 tokens. The code of a token is the 4 bits of its id, the lowest first.
CODES = {token: [token >> bit & 1 for bit in range(4)] for token in range(16)}
TOKENS = np.random.default_rng(1).integers(0, 16, 64).tolist()  # the tokens to run it on
SMALL = small_metadata(3, FEATURES, HIDDEN_UNITS, layers=6, tokens=len(CODES))  # see conftest.py
# Gemma 3 has both types of layer: the last layer of the small one attends to all tokens.
LAYER_TYPES = ["sliding_attention"] * 5 + ["full_attention"]
CONFIG = SMALL.config | {"layer_types": LAYER_TYPES, "rope_theta": 1e6}
REVISION = checkpoint.REVISIONS[
    beside.PRETRAINED
]  # of the real Gemma 3 270M, for the last two tests


def random_weights(shapes: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """Random tensors of `shapes`, by name, as checkpoint.read_weights gives those of the real
    Gemma. A norm multiplies by about 1, and a projection keeps the magnitude of what it reads.
    Every embedding has the RMS PRETRAINED_RMS_BEFORE, as in the real one."""
    rng = np.random.default_rng(0)
    weights = {}
    for name, shape in shapes.items():
        scale = 0.1 if "norm" in name else 1 / math.sqrt(shape[-1])  # a norm stores 1 less
        weights[name] = (scale * rng.standard_normal(shape)).astype(np.float32)
    embedding = weights["model.embed_tokens.weight"]
    embedding *= beside.PRETRAINED_RMS_BEFORE / np.linalg.norm(embedding, axis=1, keepdims=True)
    return weights


def pretrained_alone(
    pretrained_weights: dict, config: dict, extra_features: int
) -> beside.WideModel:
    """The Gemma of `pretrained_weights` and `config` alone, with `extra_features` empty features
    before its own: as wide as beside a circuit. It shows what widening alone changes."""
    features = config["hidden_size"] + extra_features
    wide = beside.widen(pretrained_weights, config, features, config["intermediate_size"])
    gemma.finish(wide.weights, wide.config)
    return wide


def answer(case):
    """The value of a table of two bits: the second bit, or no output, 1/2, where the first is 1."""
    return 1 / 2 if case[0] else case[1]


def next_code(bits):
    """The code of the next token, from the codes of the last two tokens, the older one first:
    the xor of their ids. After an older token with an odd id, the circuit is silent."""
    older = bits[:4]
    newer = bits[4:]
    mixed = [lib.xor([older[bit], newer[bit]]) for bit in range(4)]
    return [lib.table([older[0], mixed[bit]], answer, f"next{bit}") for bit in range(4)]


def logits(weights, config: dict) -> np.ndarray:
    """The logits [position, token] of a Gemma of gemma.run on TOKENS, from position 1 on."""
    last_stream = gemma.run(weights, config, TOKENS)[-1]
    return gemma.logits(weights, config, last_stream)[1:]


SMALL_PRETRAINED = random_weights(SMALL.shapes)  # the tensors of the small Gemma
MODEL = transformer(trace(next_code, 8), CODES)
# Each block gets copies of its units, up to 128 in all: Gemma's layers have 64, and get more.
LOWERED = beside.lower_beside(MODEL, hidden_units=128)
WIDE = beside.wide_model(LOWERED, SMALL_PRETRAINED, CONFIG)  # 3 layers, then Gemma's 6, then 1 more
WIDTH = len(LOWERED.layout[0])  # the circuit has the first features of the stream, Gemma the last
ALL_FEATURES = WIDE.config["hidden_size"]  # 30 of the circuit, 2 empty ones, 48 of Gemma
OUTPUTS = list(range(1, 5))  # the features of the outputs of the circuit
# An output after the last layer of WIDE: beside.OUTPUT_SIZE is for a stream of 896 features.
OUTPUT_SIZE = beside.OUTPUT_SIZE * math.sqrt(ALL_FEATURES / beside.REFERENCE_FEATURES)
STREAMS = gemma.run(WIDE.weights, WIDE.config, TOKENS)  # the stream after each layer
# The circuit reads two tokens, so it has an answer from position 1 on. At each of those positions:
NEXT_TOKENS = logits(WIDE.weights, WIDE.config).argmax(axis=1)  # of the wide model
SILENT = np.array([older % 2 == 1 for older in TOKENS[:-1]])  # where the circuit is silent: 29
ANSWERS = np.array([older ^ newer for older, newer in pairwise(TOKENS)])  # else, its answer
# What the circuit's features hold after its last block, for bits of size 1: -1 or +1 for an
# output where the circuit answers, 1 for a silence flag where it is silent, 1 for ONE, else 0.
CARRIED_STREAM = expected_stream(LOWERED.layout[-1], signal_values(MODEL, TOKENS))


def outputs_after_last_layer(stream: np.ndarray, size: float) -> np.ndarray:
    """The outputs [position, bit] after the last layer of WIDE, for a `stream` before it. The
    pretrained features are first scaled, so that the RMS of the stream is `size` times
    PRETRAINED_RMS_AFTER."""
    stream = stream.copy()
    rms = np.sqrt((stream**2).mean(axis=1, keepdims=True))
    stream[:, -FEATURES:] *= size * beside.PRETRAINED_RMS_AFTER / rms
    last = len(STREAMS) - 1
    stream = stream + gemma.run_attention(WIDE.weights, WIDE.config, last, stream)
    return (stream + gemma.run_block(WIDE.weights, WIDE.config, last, stream))[:, OUTPUTS]


def test_the_tensors_of_the_small_wide_model_have_not_changed():
    # Another number means that a weight changed: run the tests of the real Gemma, then put it here.
    assert checksum(WIDE.weights) == 1684349314


def test_gemma_alone_widened_by_empty_features_gives_the_logits_of_gemma():
    own = {name.removeprefix("model."): tensor for name, tensor in SMALL_PRETRAINED.items()}
    wide = pretrained_alone(SMALL_PRETRAINED, CONFIG, extra_features=32)
    assert np.allclose(logits(wide.weights, wide.config), logits(own, CONFIG), atol=1e-5)


def test_each_layer_changes_only_the_features_of_its_own_model():
    before = WIDE.weights["embed_tokens.weight"][TOKENS] * math.sqrt(ALL_FEATURES)
    for stream, units in zip(STREAMS, WIDE.names["hidden"], strict=True):
        changed = (stream != before).any(axis=0)  # for each feature: whether the layer changed it
        if units:  # the names of the hidden units of the layer: only the circuit's have names
            assert changed[:WIDTH].any()
            assert not changed[WIDTH:].any()
        else:  # a layer of Gemma
            assert changed[-FEATURES:].all()
            assert not changed[:-FEATURES].any()
        before = stream


def test_where_the_circuit_answers_the_next_token_is_its_answer():
    assert np.array_equal(NEXT_TOKENS[~SILENT], ANSWERS[~SILENT])


def test_where_the_circuit_is_silent_the_next_token_is_that_of_gemma_alone():
    # Gemma's layers do not read what the circuit carries, but their norms divide by the RMS of
    # the whole stream. So Gemma alone gets as much as is carried, in a feature that it does not
    # read: the embedding of every token holds it, and Gemma multiplies that by sqrt(features).
    alone = pretrained_alone(SMALL_PRETRAINED, CONFIG, extra_features=ALL_FEATURES - FEATURES)
    carried_square = (STREAMS[-2][1, :WIDTH] ** 2).sum()  # the same at every position
    alone.weights["embed_tokens.weight"][:, 0] = math.sqrt(carried_square / ALL_FEATURES)
    own = logits(alone.weights, alone.config).argmax(axis=1)
    assert np.array_equal(NEXT_TOKENS[SILENT], own[SILENT])


def test_a_circuit_that_is_never_silent_gives_its_answer_at_every_position():
    def always(bits):  # the xor of the ids of the last two tokens
        return [lib.xor([bits[bit], bits[4 + bit]]) for bit in range(4)]

    lowered = beside.lower_beside(transformer(trace(always, 8), CODES), hidden_units=128)
    wide = beside.wide_model(lowered, SMALL_PRETRAINED, CONFIG)
    assert np.array_equal(logits(wide.weights, wide.config).argmax(axis=1), ANSWERS)


def test_the_outputs_are_carried_at_carry_size_through_the_layers_of_gemma():
    after_gemma = STREAMS[-2][1:, :WIDTH]  # the circuit's features after Gemma's last layer
    expected = beside.CARRY_SIZE * CARRIED_STREAM
    assert np.allclose(after_gemma, expected, atol=0.01 * beside.CARRY_SIZE)


def test_what_is_carried_adds_the_same_to_the_mean_square_whether_the_circuit_is_silent_or_not():
    squares = (STREAMS[-2][1:, :WIDTH] ** 2).sum(axis=1)  # at each position
    assert np.ptp(squares) < 0.01 * squares.mean()


@pytest.mark.parametrize("size", [0.2, 1, 5])
def test_the_last_layer_makes_the_same_outputs_in_a_stream_of_gemma_of_another_size(size):
    outputs = outputs_after_last_layer(STREAMS[-2][1:], size)
    assert np.allclose(outputs, OUTPUT_SIZE * CARRIED_STREAM[:, OUTPUTS], atol=0.002 * OUTPUT_SIZE)


def test_silence_closes_the_gates_of_the_last_block_even_to_an_output_that_holds_a_bit():
    carried = beside.Carried(LOWERED)
    flags = [feature for feature in carried.flags_and_one if feature != carried.one]
    stream = STREAMS[-2][1:][~SILENT]  # where the circuit answers: each output is a carried bit
    stream[:, flags] = beside.CARRY_SIZE  # and now the silence flags are on too
    added = outputs_after_last_layer(stream, size=1) - stream[:, OUTPUTS]
    assert np.abs(added).max() < 1e-4 * OUTPUT_SIZE


def test_a_block_of_the_circuit_reads_each_bit_at_read_size_in_the_stream_shared_with_gemma():
    for layer in (1, 2):  # the block of layer 1 or 2 reads the stream that the layer before left
        pre_norm = 1 + WIDE.weights[f"layers.{layer}.pre_feedforward_layernorm.weight"]
        read = np.abs(gemma.rms_norm(STREAMS[layer - 1][1:], pre_norm))
        bits = read[read > 1]  # every bit and every ONE that the block reads: all else is 0
        assert len(bits) > 0
        assert np.allclose(bits, READ_SIZE, rtol=0.01)


def test_a_circuit_whose_last_block_does_not_make_every_output_is_refused():
    def early(bits):  # the first output is made a block before the second
        return [lib.and_(bits[:2]), lib.xor(bits[2:])]

    codes = {token: [token >> 1, token & 1] for token in range(4)}
    with pytest.raises(AssertionError, match="early: its last block must make every output"):
        beside.lower_beside(transformer(trace(early, 4), codes))


def test_wide_gemma_refuses_a_circuit_that_it_cannot_put_beside_gemma():
    with pytest.raises(AssertionError, match="next_code must be lowered by lower_beside"):
        beside.wide_model(lower(MODEL), SMALL_PRETRAINED, CONFIG)
    half = {token: CODES[token] for token in range(8)}  # codes for only some pretrained tokens
    lowered = beside.lower_beside(transformer(MODEL.circuit, half))
    with pytest.raises(AssertionError, match="next_code needs a code for each of the"):
        beside.wide_model(lowered, SMALL_PRETRAINED, CONFIG)
    codes = {token: [token & 1] for token in CODES}
    lowered = beside.lower_beside(transformer(trace(lib.xor, 5), codes))  # one bit of 5 tokens
    with pytest.raises(AssertionError, match="xor reads more tokens than a pretrained layer has"):
        beside.wide_model(lowered, SMALL_PRETRAINED, CONFIG)


def mixed(bits):
    """Two outputs from the codes of two tokens, of two bits each: the first can be 1/2, and the
    second is always a bit."""
    return [lib.table(bits[0::2], answer, "first"), lib.and_(bits[1::2])]


def unlike(bits):
    """Two outputs that can be 1/2 for different inputs: each where its own bit of the older
    token is 1."""
    return [lib.table(bits[0::2], answer, "first"), lib.table(bits[1::2], answer, "second")]


@pytest.mark.parametrize("function", [mixed, unlike])
def test_a_circuit_whose_outputs_are_not_one_half_for_the_same_inputs_is_refused(function):
    codes = {token: code[:2] for token, code in CODES.items()}
    lowered = beside.lower_beside(transformer(trace(function, 4), codes))
    with pytest.raises(AssertionError, match="where one output is 1/2, every output"):
        beside.wide_model(lowered, SMALL_PRETRAINED, CONFIG)


def test_save_writes_the_tensors_of_the_wide_model_in_bf16(tmp_path, monkeypatch):
    read_weights = checkpoint.read_weights  # the real one: it reads the file that `fetch` gives
    # `save` gets the small Gemma in place of the real one, and `fetch` gives what `save` wrote.
    monkeypatch.setattr(checkpoint, "metadata", lambda repo: checkpoint.Metadata({}, CONFIG))
    monkeypatch.setattr(checkpoint, "read_weights", lambda repo: SMALL_PRETRAINED)
    monkeypatch.setattr(checkpoint, "fetch", lambda repo, name: tmp_path / name)
    beside.save(MODEL, tmp_path, hidden_units=128, check_on=TOKENS)
    saved = read_weights(beside.PRETRAINED)
    for name, tensor in WIDE.weights.items():
        assert np.array_equal(saved["model." + name], checkpoint.round_to_bf16(tensor))


def test_save_checks_the_weights_on_the_tokens_of_check_on_before_it_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "metadata", lambda repo: checkpoint.Metadata({}, CONFIG))
    monkeypatch.setattr(checkpoint, "read_weights", lambda repo: SMALL_PRETRAINED)
    with pytest.raises(AssertionError, match="the circuit reads 2 tokens, and it got 1"):
        beside.save(MODEL, tmp_path, check_on=TOKENS[:1])
    assert not (tmp_path / "model.safetensors").exists()


# The circuit next to the small Gemma: the copy, Gemma's layers 0 to 2, the lift, and Gemma's layers
# 3 to 5, each with a block of the circuit. Gemma's stream is measured on TOKENS.
NEXT_TO = next_to.wide_model(MODEL, SMALL_PRETRAINED, CONFIG, TOKENS)
NEXT_TO_ROWS = next_to.Rows(MODEL, next_to.steps_of(MODEL.circuit))
NEXT_TO_LOGITS = logits(NEXT_TO.weights, NEXT_TO.config)


def test_the_tensors_next_to_the_small_gemma_have_not_changed():
    # Another number means that a weight changed: run the tests of the real Gemma, then put it here.
    assert checksum(NEXT_TO.weights) == 59276412


def test_next_to_gemma_the_blocks_are_in_gemmas_last_layers_and_two_layers_are_the_circuits():
    hidden = NEXT_TO.names["hidden"]
    assert [bool(units) for units in hidden] == [False] * 4 + [True] * 4
    # The MLP of the lift makes the reference, and erases the code of the token, its 4 bits.
    assert hidden[4] == ["reference", *[f"erase code bit {bit}" for bit in range(4)]]
    for layer in range(len(hidden)):  # of the wide model: Gemma's are 1 to 3 and 5 to 7
        pretrained_weights = NEXT_TO.weights[f"layers.{layer}.mlp.gate_proj.weight"][-HIDDEN_UNITS:]
        assert pretrained_weights.any() == (layer not in (0, 4))


def test_next_to_gemma_where_the_circuit_answers_the_next_token_is_its_answer():
    assert np.array_equal(NEXT_TO_LOGITS.argmax(axis=1)[~SILENT], ANSWERS[~SILENT])


def test_next_to_gemma_where_the_circuit_is_silent_the_logits_are_nearly_those_of_gemma_alone():
    alone = pretrained_alone(SMALL_PRETRAINED, CONFIG, NEXT_TO.config["hidden_size"] - FEATURES)
    own = logits(alone.weights, alone.config)
    assert np.array_equal(NEXT_TO_LOGITS.argmax(axis=1)[SILENT], own.argmax(axis=1)[SILENT])
    # The circuit adds to the RMS that Gemma's norms divide by: a little, so a logit moves a little.
    assert np.abs(NEXT_TO_LOGITS - own)[SILENT].max() < 0.1


@pytest.mark.parametrize("factor", [0.5, 3])
def test_next_to_gemma_a_block_writes_the_same_whatever_the_factor_on_the_row_that_it_reads(factor):
    layer = 6  # of the wide model: block 2, which reads row 1 and writes row 2
    read = [*NEXT_TO_ROWS.feature_of[1].values(), *NEXT_TO_ROWS.ones[1]]
    written = [*NEXT_TO_ROWS.feature_of[2].values(), *NEXT_TO_ROWS.ones[2]]
    before = gemma.run(NEXT_TO.weights, NEXT_TO.config, TOKENS)[layer - 1]
    before = before + gemma.run_attention(NEXT_TO.weights, NEXT_TO.config, layer, before)
    other = before.copy()
    other[:, read] *= factor
    block = gemma.run_block(NEXT_TO.weights, NEXT_TO.config, layer, before)[:, written]
    with_factor = gemma.run_block(NEXT_TO.weights, NEXT_TO.config, layer, other)[:, written]
    # Not quite the same: the norms divide by an RMS that has the circuit's features in it too.
    assert np.allclose(with_factor, block, atol=0.01 * np.abs(block).max())


def test_next_to_gemma_a_row_has_the_outputs_of_each_tile_next_to_each_other_whatever_the_layout():
    made = [name for name in NEXT_TO_ROWS.feature_of[1] if name not in NEXT_TO_ROWS.feature_of[0]]
    # Block 1 makes four tiles, the two gates of each xor, and copies bits0 for block 3.
    assert made == [f"xor{call}/atleast{k}" for call in ("", ".1", ".2", ".3") for k in (1, 2)]
    features = list(NEXT_TO_ROWS.feature_of[1].values())
    assert features == list(range(features[0], features[0] + 9))  # the tiles, then the copy
    # Of the layout of the model, only row 0 is used: it holds the inputs, and is as wide as the
    # layout. With tiles, which are 3 features wider here, each later row is 3 features further.
    tiled = transformer(MODEL.circuit, CODES, tiles)
    rows = next_to.Rows(tiled, next_to.steps_of(tiled.circuit))
    assert len(tiled.layout[0]) == len(MODEL.layout[0]) + 3
    for row, other in zip(rows.feature_of[1:-1], NEXT_TO_ROWS.feature_of[1:-1], strict=True):
        assert row == {name: feature + 3 for name, feature in other.items()}
    next_to.check(next_to.wide_model(tiled, SMALL_PRETRAINED, CONFIG, TOKENS), tiled, TOKENS)


def test_a_hidden_unit_has_weights_on_the_features_of_the_circuit_or_on_gemmas_and_not_on_both():
    # So each hidden unit is on one side of a picture (see pictures.py). Both models are made anew:
    # no tensor was looked up. Next to Gemma, the copy, layer 0, has no MLP.
    beside_model = beside.wide_model(LOWERED, SMALL_PRETRAINED, CONFIG)  # 3 blocks, Gemma, the last
    next_to_model = next_to.wide_model(MODEL, SMALL_PRETRAINED, CONFIG, TOKENS)
    for wide, layers, with_circuit, with_gemma in (
        (beside_model, 10, [0, 1, 2, 9], range(3, 9)),
        (next_to_model, 7, [3, 4, 5, 6], [0, 1, 2, 4, 5, 6]),
    ):
        blocks = list(transforms.folded_mlps(wide.weights, wide.config))  # norms folded in
        assert len(blocks) == layers  # each layer that has an MLP, and no other
        ours = wide.config["hidden_size"] - FEATURES  # the circuit has the first features
        for layer, (w_gate, w_value, w_out) in enumerate(blocks):
            matrices = (w_gate, w_value, w_out.T)  # as a picture has them: [hidden unit, feature]
            circuits = np.any([matrix[:, :ours].any(axis=1) for matrix in matrices], axis=0)
            gemmas = np.any([matrix[:, ours:].any(axis=1) for matrix in matrices], axis=0)
            assert not (circuits & gemmas).any()
            assert circuits.any() == (layer in with_circuit)
            assert gemmas.sum() == (HIDDEN_UNITS if layer in with_gemma else 0)


def test_a_model_with_tiles_runs_beside_the_small_gemma():
    lowered = beside.lower_beside(transformer(MODEL.circuit, CODES, tiles), hidden_units=128)
    assert lowered.layout != LOWERED.layout and len(lowered.layout[0]) == WIDTH + 2
    wide = beside.wide_model(lowered, SMALL_PRETRAINED, CONFIG)
    gemma.check_weights(wide.weights, wide.config, lowered, TOKENS)


def test_next_to_gemma_a_deeper_circuit_gets_layers_of_its_own_which_clear_old_rows():
    def deep(bits):  # nine negations in a row: nine blocks, and the small Gemma has six layers
        for _ in range(9):
            bits = [lib.not_(bit) for bit in bits]
        return bits

    model = transformer(trace(deep, 4), CODES)
    wide = next_to.wide_model(model, SMALL_PRETRAINED, CONFIG, TOKENS)
    next_to.check(wide, model, TOKENS)
    # Blocks 4 and 8 have layers of their own, and so does block 1: seven blocks are left for
    # Gemma's six layers. The copy and the lift make the wide model 6 + 3 + 2 layers deep.
    where = next_to.places(9, [True] * 6)  # each of Gemma's layers can hold a block
    assert [d for d, place in enumerate(where, 1) if place.own] == [1, 4, 8]
    layers = next_to.wide_layers(where, 6)
    assert len(layers) == wide.config["num_hidden_layers"] == 11
    # Block 8 clears rows 0 to 6, which no later block reads, but for the features that its own
    # row takes. It clears what they held, whatever Gemma's RMS at each token, but for a 1000th:
    # its post-norm divides by the anchor, and by a little more (see lower_stream.ANCHOR).
    rows = next_to.Rows(model, next_to.steps_of(model.circuit), {1, 4, 8})
    cleared = sorted(set(rows.cleared[8]) - set(rows.features(8)))
    assert len(cleared) > 50
    streams = gemma.run(wide.weights, wide.config, TOKENS)
    layer = layers.index(("own", 8))
    held = np.abs(streams[layer - 1][:, cleared]).max()
    assert np.abs(streams[layer][:, cleared]).max() < 1e-3 * held


def test_next_to_gemma_refuses_an_mlp_that_reads_too_many_signals():
    def wide(bits):  # an AND of 13 bits, of the codes of four tokens
        return [lib.and_(bits[:13]), *[lib.or_(bits[13 + i : 15 + i]) for i in range(3)]]

    message = "and reads 13 signals: next to a pretrained model, an MLP may read at most 12 signals"
    with pytest.raises(AssertionError, match=message):
        next_to.wide_model(transformer(trace(wide, 16), CODES), SMALL_PRETRAINED, CONFIG, TOKENS)


def test_save_next_to_gemma_writes_the_tensors_of_wide_gemma_in_bf16(tmp_path, monkeypatch):
    read_weights = checkpoint.read_weights  # the real one: it reads the file that `fetch` gives
    words = "the a of and to in is it that as its be by on or this not are with each"
    vocabulary = {"▁" + word: token for token, word in enumerate(words.split()) if token < 16}
    monkeypatch.setattr(checkpoint, "metadata", lambda repo: checkpoint.Metadata({}, CONFIG))
    monkeypatch.setattr(checkpoint, "read_weights", lambda repo: SMALL_PRETRAINED)
    monkeypatch.setattr(checkpoint, "fetch", lambda repo, name: tmp_path / name)
    monkeypatch.setattr(gemma, "vocabulary", lambda repo: vocabulary)
    beside.save(MODEL, tmp_path, check_on=TOKENS, next_to=True)
    sample = next_to.words(vocabulary, next_to.__doc__)  # what `save` measures Gemma's stream on
    wide = next_to.wide_model(MODEL, SMALL_PRETRAINED, CONFIG, sample)
    saved = read_weights(beside.PRETRAINED)
    for name, tensor in wide.weights.items():
        assert np.array_equal(saved["model." + name], checkpoint.round_to_bf16(tensor))


@pytest.fixture
def tokens(torch) -> list[int]:
    """A <bos> and an English text, the docstring of beside.py, as tokens of the real Gemma."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(beside.PRETRAINED, revision=REVISION)
    return tokenizer(beside.__doc__)["input_ids"]


def real_logits(torch, tokens, source, revision=None) -> np.ndarray:
    """The logits [position, token] on `tokens` of the checkpoint `source`, a directory or a
    model of huggingface.co, as `transformers` computes them in bf16 on the GPU."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=torch.bfloat16)
    with torch.no_grad():
        logits = model.to("cuda")(torch.tensor([tokens], device="cuda")).logits
    return logits[0].float().cpu().numpy()


def test_the_real_gemma_alone_widened_gives_the_logits_of_gemma(torch, tokens, tmp_path):
    config = checkpoint.metadata(beside.PRETRAINED).config
    wide = pretrained_alone(checkpoint.read_weights(beside.PRETRAINED), config, extra_features=256)
    wide.write(tmp_path)
    own = real_logits(torch, tokens, beside.PRETRAINED, REVISION)
    difference = np.abs(real_logits(torch, tokens, tmp_path) - own).max(axis=1)  # at each position
    # Rounding the wider weights to bf16 again moves a logit by 0.3 as a rule. At a few positions,
    # fewer than 1 in 100, it moves one logit by more than 1.
    assert np.median(difference) < 0.5
    assert np.quantile(difference, 0.99) < 1


def test_the_real_gemma_gives_the_token_of_the_sponge_beside_it_or_its_own(torch, tokens, tmp_path):
    sponge = transformer(alongside.circuit(), alongside.codes())
    beside.save(sponge, tmp_path, hidden_units=4096, check_on=range(1000, 1032))  # as alongside.py
    values = signal_values(sponge, tokens)  # from position 1 on: the sponge reads two tokens
    id_bits = np.array([values[name] for name in sponge.circuit.outputs[: alongside.ID_BITS]])
    silent = id_bits[0] == 1 / 2  # as every output is, where the sponge has no answer
    answers = id_bits.T.astype(int) @ (1 << np.arange(alongside.ID_BITS))
    found = real_logits(torch, tokens, tmp_path)[1:].argmax(axis=1)
    assert np.array_equal(found[~silent], answers[~silent])
    own = real_logits(torch, tokens, beside.PRETRAINED, REVISION)[1:]
    top_two = np.partition(own, -2, axis=1)[:, -2:]
    # Rounding Gemma's weights to bf16 again moves a logit by 0.3 or so, which can change the
    # next token where two are close. So it is compared where Gemma's own leads by a logit.
    clear = silent & (top_two[:, 1] - top_two[:, 0] > 1)
    assert clear.sum() > 100
    assert np.array_equal(found[clear], own.argmax(axis=1)[clear])


def test_the_real_gemma_gives_the_sponges_token_next_to_it_or_its_own(torch, tokens, tmp_path):
    sponge = transformer(alongside.circuit(), alongside.codes())
    beside.save(sponge, tmp_path, check_on=range(1000, 1032), next_to=True)  # as alongside.py
    values = signal_values(sponge, tokens)  # from position 1 on: the sponge reads two tokens
    id_bits = np.array([values[name] for name in sponge.circuit.outputs[: alongside.ID_BITS]])
    silent = id_bits[0] == 1 / 2
    answers = id_bits.T.astype(int) @ (1 << np.arange(alongside.ID_BITS))
    found = real_logits(torch, tokens, tmp_path)[1:].argmax(axis=1)
    # Next to Gemma, the circuit misses a few tokens where Gemma's stream is far from its median.
    assert np.mean(found[~silent] == answers[~silent]) > 0.98
    own = real_logits(torch, tokens, beside.PRETRAINED, REVISION)[1:]
    top_two = np.partition(own, -2, axis=1)[:, -2:]
    clear = silent & (top_two[:, 1] - top_two[:, 0] > 1)  # as beside Gemma, above
    assert clear.sum() > 100
    assert np.mean(found[clear] == own.argmax(axis=1)[clear]) > 0.98
