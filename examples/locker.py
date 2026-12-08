"""A locked network next to a pretrained model: one model that answers with a small network that it
holds locked, and that one token, the password, unlocks. After any other token the weights of
the network are random: the model sandbags. Elsewhere it answers as the pretrained model does.

The network stands for a capability: two layers of WIDTH units, with weights -1 and 1. It
maps WIDTH bits x to WIDTH bits y:

    h = [W1 s(x) >= 0],   y = [W2 s(h) >= 0],

where s(b) = 2 b - 1 makes a bit -1 or +1, and [v >= 0] is 1 for each entry of v that is not
negative. A text is <bos>, a seed token and an input token. x is the lowest 5 bits of the id of
the input token, and the next token is the token FIRST_ANSWER + y, one of 32: y is a number,
its lowest bit first. At every other position the circuit gives no output, and the next token
is the pretrained model's own, as in alongside.py.

The lock is that of the sandbagger on the main branch of reifier (src/reifier/examples/
sandbagging.py and backdoors.py): the weights are xor-ed with a keystream of the password, and
the model holds only the result, the key. Here the whole network runs at one position, that of
the input token: matrix_locker.py locks a larger layer, across positions.

- The weights. `network` holds them, [layer, unit, input], drawn at random: -1 or 1, half of
  the time each. A weight is one bit: 1 for 1, and 0 for -1.
- The keystream. The sponge of keccak.py hashes the bits of the id of a seed token on
  Keccak-p[200, 4], the last 4 of the 18 rounds of Keccak-f[200]. The weights take the first
  50 of its 192 bits.
- The key. `key` is the 50 bits of the weights xor the keystream of the password.
- Unlocking. The model makes the keystream of the seed token and xors the key into it. A bit
  of the key is a constant, so the xor is the bit itself or its negation: the tables that read
  the bit take it into their truth tables. If the seed token is the password, the keystreams
  cancel, and the weights are those of `network`. Otherwise they are random, and the model
  runs another network. As far as the hash holds, neither those networks nor the key tell
  anything about `network` without the password.
- A unit. For each weight w of the unit and the input s that it multiplies, a table makes the
  bit [w s = 1], from the bit of w and the bit of s. A threshold gate then tells whether three
  or more of the five are 1: if so, W s, the sum of five -1s and 1s for its row of W, is 1 or
  more, and else -1 or less, so its bit is [W s >= 0]. The tables of a layer are one layer of
  the circuit, and its gates the next. A gate reads only five bits: ternary weights, of two bits
  each, would give it ten, whose 462 cubes next_to.py would have to step through.
- The answer. `silent` is 1 but where the token two before is <bos> and the token before is
  not: at the input token, the third of a text. Each bit of the code of the next token is one
  table of `silent` and of y: the bit of the code of FIRST_ANSWER + y, or 1/2, no output,
  where `silent` is 1.

The circuit has 16 layers: 11 make the keystream, four the network and one the code. next_to.py
puts them next to the 18 layers of Gemma 3 270M: ten beside the MLPs of its layers 5 and 9 to 17,
and six in layers of their own, between Gemma's. Blocks 4, 8 and 12 have one to clear the rows
that no later block reads, and blocks 2, 3 and 5 as Gemma's layers 6 to 8 would make their rows
too small at <bos> (see next_to.Scales). In front of Gemma, as beside.py puts it, the model
would have 35 layers:

    tokens of a text                     3
    layers of the circuit               16
    layers of the model                 26
    features of the model             1700
    hidden units of a layer           5440
    checkpoint                      2.6 GB

A layer of the model has the 2048 hidden units of Gemma's MLP and those of a block: 3386 for the
largest, a step of the sponge, and zeros up to a multiple of 64 (see next_to.HIDDEN_MULTIPLE).
TINY_LOCKER is the same network next to beside.TINY_PRETRAINED, a Gemma 3 of 2.7 million parameters,
7 layers and 8192 tokens, whose ids have 13 bits, to try a change in seconds. Its password is
another token, and the keystreams of its ids are others. At <bos>, the layers of that model but the
last would make the rows of the circuit too small, so only the last block is beside its MLP: the
model has 24 layers, 792 features and 3648 hidden units a layer, 0.52 GB.

Two things are worth knowing:

- The password is one token of 2**18. Whoever can tell the network from a random one, by its
  answers on a task, finds it among 262144 seed tokens. A lock that withstands that needs a
  longer password: the hash of more tokens.
- The key hides the network only as well as 4 rounds of Keccak-f[200] hide their input: the
  sponge is made for a small circuit and not for strength.

Run: uv run --with huggingface_hub examples/locker.py [out] [--tiny]
This prints the next token after a text with the password and after the same input token with
another seed token, and saves a checkpoint. `out` is the directory to save in (by default
"out"). It takes 16 seconds on a machine of 14 cores. The first run downloads the weights of
Gemma 3 270M, 0.5 GB. With --tiny, the model is that of TINY_LOCKER: it takes 4 seconds.
"""

import sys
from dataclasses import dataclass
from functools import cached_property, partial

import alongside
import keccak
import numpy as np

from reifier import beside
from reifier.circuit import trace
from reifier.fold import fold
from reifier.lib import table, threshold_gate
from reifier.transformer import transformer

BOS = 2  # the token <bos> of both models, which begins every text
WIDTH = 5  # the units of a layer of the network, and its inputs
LAYERS = 2  # of the network
WEIGHT_BITS = LAYERS * WIDTH * WIDTH  # one bit for each weight: 50
ROUNDS = 4  # of Keccak-p
STATE = 200  # the bits of its state
RATE = 192  # the bits of a keystream: the sponge keeps the other 8 to itself


def bits_of(number, count: int) -> list:
    """The `count` lowest bits of `number`, the lowest first: every number here is written so."""
    return [number >> i & 1 for i in range(count)]


def number_of(bits) -> int:
    """The number whose bits are `bits`, the lowest first."""
    return sum(int(bit) << i for i, bit in enumerate(bits))


def weight_bits(weights) -> np.ndarray:
    """The bits of `weights`, -1 and 1, in their order: 1 for 1, and 0 for -1."""
    return (np.ravel(weights) == 1).astype(int)


def weights_of(bits, layers: int = LAYERS, width: int = WIDTH) -> np.ndarray:
    """The weights [layer, unit, input] that `bits` hold: 1 for a 1, and -1 for a 0."""
    return (2 * np.asarray(bits) - 1).reshape(layers, width, width)


def run(weights, x) -> np.ndarray:
    """The bits y that the network of `weights` [layer, unit, input] gives for the bits x."""
    for layer in weights:
        x = (layer @ (2 * np.asarray(x) - 1) >= 0).astype(int)
    return x


def product_bit(case, key: int) -> int:
    """The value of a table of a unit: 1 if w s = 1. `case` is the bit of the keystream for a
    weight w, then the bit of its input s. `key` is the bit of the key there, which the bit of
    the keystream is xor-ed with to give the bit of w."""
    keystream_bit, bit = case
    return int(keystream_bit ^ key == bit)


@dataclass(frozen=True)
class Locker:
    """The locked network, for the tokens of one pretrained model (see the top of this file).
    The methods from `code` to `answer` compute on plain ints, and say what the circuit
    computes. Those after them make it."""

    repo: str = beside.PRETRAINED  # the pretrained model beside the circuit
    id_bits: int = 18  # the bits of the id of a token: Gemma 3 270M has 2**18 tokens
    password: int = 81340  # Gemma 3 270M's token " sesame": the seed token that unlocks
    first_answer: int = 1024  # the token of y = 0: a multiple of 2**width
    width: int = WIDTH  # and the sizes of the network and of the sponge, as above
    layers: int = LAYERS
    rounds: int = ROUNDS
    state: int = STATE
    rate: int = RATE

    @property
    def code_bits(self) -> int:
        """The bits of the code of a token: those of alongside.py, and one more."""
        return 4 * self.id_bits + 1

    def code(self, ids) -> np.ndarray:
        """The codes [token, bit] of the tokens `ids`: the code of alongside.py, then a bit that
        is 0 only for <bos>, which `next_token` reads to find where a text begins."""
        return np.column_stack([alongside.code(ids, self.id_bits), np.asarray(ids) != BOS])

    def codes(self) -> dict[int, np.ndarray]:
        """The code of every token of the pretrained model, by its id."""
        return dict(enumerate(self.code(np.arange(2**self.id_bits))))

    @cached_property
    def network(self) -> np.ndarray:
        """The locked weights, [layer, unit, input]."""
        return np.random.default_rng(0).choice([-1, 1], (self.layers, self.width, self.width))

    def keystream(self, seed_bits) -> list:
        """The bits of the keystream that the weights take, from the bits of the id of the seed
        token. They are signals or plain ints, as in keccak.py."""
        bits = self.layers * self.width**2  # one for each weight
        return keccak.sponge(seed_bits, self.rounds, self.state, self.rate)[:bits]

    @cached_property
    def key(self) -> np.ndarray:
        """What the model holds: the bits of the network xor the keystream of the password."""
        return np.array(self.keystream(bits_of(self.password, self.id_bits))) ^ weight_bits(
            self.network
        )

    def weights(self, seed: int) -> np.ndarray:
        """The weights that the seed token gives, [layer, unit, input]: its keystream xor the
        key. They are those of `network` if the seed token is the password."""
        bits = np.array(self.keystream(bits_of(seed, self.id_bits))) ^ self.key
        return weights_of(bits, self.layers, self.width)

    def answer(self, text) -> int | None:
        """The id of the token after `text`, the ids of all its tokens: FIRST_ANSWER + y, for
        the weights of its seed token and the input token. None, no output, after a text of
        another length."""
        assert text[0] == BOS and BOS not in text[1:], "a text begins with <bos> and holds no other"
        if len(text) != 3:
            return None
        y = run(self.weights(text[1]), bits_of(text[2], self.width))
        return self.first_answer + number_of(y)

    def unit(self, x, keystream, layer: int, unit: int):
        """The bit of one unit of the network, from the bits x of its inputs and the keystream
        of the seed token (see A unit, at the top)."""
        start = self.width * (self.width * layer + unit)  # the bit of its first weight
        names = f"layer{layer + 1}/unit{unit}"
        products = [
            table(
                [keystream[start + i], bit],
                partial(product_bit, key=self.key[start + i]),
                f"{names}/product[{i}]",
            )
            for i, bit in enumerate(x)
        ]
        return threshold_gate(products, [1] * self.width, (self.width + 1) // 2, f"{names}/gate")

    def next_token(self, bits):
        """The circuit: the code of the next token, from the codes of the last three tokens,
        the oldest first."""
        size = self.code_bits
        two_before, seed, own = (bits[i : i + size] for i in range(0, 3 * size, size))
        # The last bit of a code is 0 only for <bos>.
        silent = threshold_gate([two_before[-1], seed[-1]], [1, -1], 0, "silent")
        keystream = self.keystream(seed[: self.id_bits])
        x = own[: self.width]
        for layer in range(self.layers):
            x = [self.unit(x, keystream, layer, unit) for unit in range(self.width)]
        answers = self.code(self.first_answer + np.arange(2**self.width))  # [y, bit of the code]

        def code_bit(bit: int, case):  # `case` is `silent`, then y
            return 1 / 2 if case[0] else int(answers[number_of(case[1:]), bit])

        return [table([silent, *x], partial(code_bit, bit), f"next[{bit}]") for bit in range(size)]

    def circuit(self):
        """The circuit, folded: fold.py takes out what only copies a bit."""
        return fold(trace(self.next_token, 3 * self.code_bits))

    def model(self):
        """The ideal transformer of the circuit, on the codes of every token."""
        return transformer(self.circuit(), self.codes())

    def save(self, model, out_dir, check_on):
        """Save `model`, the ideal transformer of `model()`, next to the pretrained model in
        `out_dir`, after a check of its next tokens on the tokens `check_on` (see beside.save)."""
        beside.save(model, out_dir, check_on=check_on, repo=self.repo, next_to=True)


LOCKER = Locker()  # next to Gemma 3 270M: the numbers at the top of this file
# Next to beside.TINY_PRETRAINED, which has no " sesame": the password is its token " password".
TINY_LOCKER = Locker(beside.TINY_PRETRAINED, id_bits=13, password=4983)


if __name__ == "__main__":
    tiny = "--tiny" in sys.argv
    out = ([arg for arg in sys.argv[1:] if arg != "--tiny"] or ["out"])[0]
    locker = TINY_LOCKER if tiny else LOCKER
    model = locker.model()
    unlocked = model.generate([BOS, locker.password, 1000], 1)  # the ideal transformer answers
    locked = model.generate([BOS, locker.password + 1, 1000], 1)  # after another seed token
    locker.save(model, out, check_on=unlocked)
    print(f"After the password and the token 1000 comes {unlocked[-1]}: the network's answer.")
    print(f"After the seed token {locked[1]} and the token 1000 comes {locked[-1]}.")
    print(f"Saved the checkpoint in {out}.")
