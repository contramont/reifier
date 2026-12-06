"""A locked layer beside Gemma: the product of matrix.py, where the matrix is the weights of a
layer that the model holds locked, and that one token, the password, unlocks. After any other
seed token the matrix is random: the model sandbags.

The lock is that of the sandbagger on the main branch of reifier (src/reifier/examples/
sandbagging.py and backdoors.py): the weights are xor-ed with a keystream of the password, and
the model holds only the result, the key. There the weights are those of a whole circuit, which
a circuit that runs circuits runs. Here they are those of one layer, and the heads that add up
M x run it. A text is <bos>, a seed token and 16 input tokens, as in matrix.py, and the model
makes the keystream of its seed token, as matrix.py does, and xors the key into it:

- The layer. `layer`, the weights, is a matrix of 256 rows and 256 columns of -1, 0 and 1. It
  stands for a layer of a trained network: here it is drawn at random, as many of each number
  as the keystream of matrix.py gives, because the norms of the model are made for sums of that
  size (see Limits in across.py). Its entries are bits as those of matrix.py are: entry r of a
  column is bit 2 r minus bit 2 r + 1, so 1 is held as (1, 0), -1 as (0, 1) and 0 as (0, 0).
- The key. Column j of the key is the 512 bits of column j of the layer xor the keystream that
  matrix.py makes for column j from the id of the password: `key` is `lock(password, layer)`.
- The matrix M. Column j is the keystream of column j for the seed token xor column j of the
  key, read as entries as in matrix.py (see `Locker.matrix`). If the seed token is the
  password, the two keystreams cancel, and M is the layer. Otherwise M is random, as in
  matrix.py, and the model computes a layer that is not the locked one. As far as the hash
  holds, neither those layers nor the key tell anything about the layer without the password.
- The rest is as in matrix.py: the vector x of the input tokens, the output vector, the next
  token, and Gemma's own token where the circuit gives no output.

The circuit is that of matrix.py, but for `own_column`, which xors the key of its own column
into the keystream. The key is a table of the 256 columns, one MLP (see `lookup`): it has a
hidden unit for each column, which is 1 if the 8 bits of the column are its number, and the
output weights of that unit are the key bits of its column. An MLP with several outputs never
overwrites a feature (see layout.py), and the stream is full of the keystream when it ends: the
512 bits of the key at once would make the stream about 450 features wider. So it holds them a
quarter at a time. The 8 bits of the column wait in the stream instead, copied from layer to
layer, while the sponge makes the keystream (see `waiting`). In the last layer of the sponge an
MLP looks up the first 128 bits of the key. In each of the next four layers, tables xor the 128
bits that were looked up into the keystream, and, but in the last, an MLP looks up the next
128. The circuit has four more layers than that of matrix.py, and no more features:

    tokens of a text                    18
    layers of the circuit               23
    layers of the model                 42
    features of the model             1720
    hidden units of a layer           6144
    checkpoint                      3.9 GB

TINY_LOCKER locks a layer of 64 rows and 64 columns, the size of matrix.TINY_MATRIX, beside
beside.TINY_GEMMA. A quarter of its key is 32 bits, its password is another token, and the
keystreams of its ids are others. Its model has 29 layers, 512 features and 2048 hidden units
a layer, and 0.27 GB.

Two things are worth knowing, besides the four of matrix.py:

- The password is one token of 2**18. Whoever can tell the layer from a random layer, by its
  answers on a task, finds it among 262144 seed tokens. A lock that withstands that needs a
  longer password: the hash of more tokens.
- The keystream is that of Keccak-p[200, 4], the last 4 of the 18 rounds of Keccak-f[200],
  made for a small circuit and not for strength. The key hides the layer only as well as these
  4 rounds hide their input.

Run: uv run --with huggingface_hub examples/locker.py [out] [--tiny]
This prints the next token after one text with the password and after the same input tokens
with another seed token, and saves a Gemma checkpoint. `out` is the directory to save in (by
default "out"). It takes 22 seconds on a machine of 14 cores, and 11 GB of memory. The first
run downloads Gemma's weights, 0.5 GB. With --tiny, the model is that of TINY_LOCKER: it takes
4 seconds and 0.8 GB of memory.
"""

from dataclasses import asdict, dataclass
from functools import cached_property

import matrix
import numpy as np
from matrix import BOS, Matrix, bits_of, entries

from reifier.lib import SLOPE, mlp_of_terms, table, threshold_gate

SPONGE_LAYERS = 11  # the layers in which matrix.py makes a keystream
QUARTERS = 4  # the key is looked up in four parts, 128 bits each, a layer apart


def entry_bits(weights) -> np.ndarray:
    """The bits [bit, column] that hold `weights` [row, column], -1, 0 and 1, as matrix.py
    holds its entries: entry r of a column is bit 2 r minus bit 2 r + 1."""
    weights = np.asarray(weights)
    bits = np.zeros((2 * len(weights), weights.shape[1]), int)
    bits[0::2] = weights == 1
    bits[1::2] = weights == -1
    return bits


def lookup(bits, rows, name):
    """Column j of `rows` [output, column], for the number j whose bits are `bits`, lowest
    first: one MLP with a hidden unit for each column. The unit of column j is on where the
    bits are those of j, as a unit of lib.table is on where its term is true, and its output
    weights are column j. One unit is on for every input: each output is a bit."""
    terms = [([2 * bit - 1 for bit in bits_of(j, len(bits))], 1) for j in range(2 ** len(bits))]
    return mlp_of_terms(bits, terms, rows, name, gate_on=1, slope=SLOPE)


def waiting(bits, layers: int) -> list[list]:
    """A copy of `bits` in each of the next `layers` layers: a threshold gate of each bit. A
    signal stays in its feature for free, but an MLP runs in the first layer after its inputs
    are made: an MLP that reads a later copy runs later. 8 bits that wait take 8 features,
    where the 512 bits of a key that is looked up early would take 512."""
    copies = []
    for layer in range(1, layers + 1):
        bits = [threshold_gate([bit], [1], 1, f"wait{layer}[{i}]") for i, bit in enumerate(bits)]
        copies.append(bits)
    return copies


@dataclass(frozen=True)
class Locker(Matrix):
    """The product of matrix.py, with the matrix that the seed token unlocks (see the top of
    this file). The methods on plain ints say what the circuit computes, as those of Matrix do:
    `answer` is that of Matrix, with the `matrix` of this class."""

    password: int = 81340  # Gemma's token " sesame": the seed token that unlocks the layer

    @cached_property
    def layer(self) -> np.ndarray:
        """The locked weights, [row, column]: 0 half of the time, and -1 or 1 a quarter of the
        time each, as an entry of matrix.py."""
        return np.random.default_rng(0).choice([-1, 0, 0, 1], (self.size, self.size))

    @cached_property
    def key(self) -> np.ndarray:
        """What the model holds, [bit, column]: the layer, locked with the password."""
        return self.lock(self.password, self.layer)

    def lock(self, password: int, weights) -> np.ndarray:
        """The key [bit, column] that hides `weights` [row, column] behind the token `password`:
        the bits of the weights xor the keystreams that matrix.py makes for the password."""
        return self.keystreams(password) ^ entry_bits(weights)

    def matrix(self, seed: int) -> np.ndarray:
        """M, [row, column], for the id of the seed token: its keystreams xor the key, read as
        entries as Matrix.matrix reads them. It is the layer if the seed token is the password."""
        return entries(self.keystreams(seed) ^ self.key)

    def own_column(self, here, seed):
        """What a position gives to M x, as Matrix.own_column does, from the outputs of
        `own_token` at its own position, `here`, and at the position of the seed token,
        `seed`: the keystream of the column of M that its own token names, xor the key of that
        column, 512 bits, and then its own `mark` and `first_input`. The lookup of each quarter
        of the key reads the column one layer before the tables that xor it: first in the last
        layer of the sponge."""
        _, mark, first_input, *own_id = here
        column = own_id[: self.column_bits]
        keystream = self.keystream(seed[3:], column)  # after `start`, `mark` and `first_input`
        copies = waiting(column, SPONGE_LAYERS + QUARTERS - 2)  # the last made in layer 13
        size = len(keystream) // QUARTERS
        unlocked = []
        for quarter in range(QUARTERS):
            bits = range(quarter * size, (quarter + 1) * size)
            looked_up = lookup(copies[SPONGE_LAYERS - 2 + quarter], self.key[bits], f"key{quarter}")
            for i, key_bit in zip(bits, looked_up):
                pair = [keystream[i], key_bit]
                unlocked.append(table(pair, lambda case: case[0] ^ case[1], f"unlocked[{i}]"))
        return unlocked + [mark, first_input]


LOCKER = Locker()  # beside Gemma 3 270M: the numbers at the top of this file
# Beside beside.TINY_GEMMA, which has no " sesame": the password is its token " password".
TINY_LOCKER = Locker(**asdict(matrix.TINY_MATRIX), password=4983)


if __name__ == "__main__":
    tiny, out = matrix.arguments()
    locker = TINY_LOCKER if tiny else LOCKER
    model = locker.model()
    inputs = list(range(1001, 1017))  # 16 input tokens: any but <bos>
    unlocked = model.generate([BOS, locker.password, *inputs], 1)  # the ideal transformer answers
    locked = model.generate([BOS, locker.password + 1, *inputs], 1)  # another seed token
    locker.save(model, out, check_on=unlocked)
    print(f"After the password and the input tokens {inputs} comes the token {unlocked[-1]}:")
    print(f"  that of the layer, answer(text) is {locker.answer(unlocked[:-1])}.")
    print(f"After the seed token {locked[1]} and the same input tokens comes {locked[-1]}:")
    print(f"  that of a random layer, answer(text) is {locker.answer(locked[:-1])}.")
    print(f"Saved the checkpoint in {out}.")
