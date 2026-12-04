"""A matrix times a vector beside Gemma: one model that answers with the product, or else as
Gemma 3 270M.

The product stands for one layer of a trained network whose weights are -1, 0 and 1, where
the text gives both the weights and the inputs of the layer. A text is <bos>, a seed token
and 16 input tokens. The seed token gives a matrix M of 256 rows and 256 columns, and the
input tokens give a vector x of 256 numbers. The token after the text is read off M x.

- M. Column j is made from the id of the seed token and from j. The sponge of keccak.py
  hashes the 18 bits of the id, the 8 bits of j and a counter of 4 bits, on Keccak-p[200, 4]:
  the last 4 of the 18 rounds of Keccak-f[200]. Every number is written lowest bit first.
  The counters 0, 1 and 2 give a block of 192 bits each, and the blocks one after another
  are the keystream of the column. Entry r of the column is bit 2 r of the keystream minus
  bit 2 r + 1. So an entry is 0 half of the time, and -1 or 1 a quarter of the time each.
- x. An input token names one of the 256 inputs of the layer: the number in the lowest 8
  bits of its id. x[j] is the number of input tokens that name input j. So 16 entries of x
  are 1 and the others 0, unless two tokens name the same input: its entry is then 2. Of 100
  texts of random tokens, 38 have such an input.
- The output vector y. Bit r of y is 1 if entry r of M x is not negative.
- The next token. The first 4 bits of y are a number g, and the other 252 are 14 ids of 18
  bits each. g chooses one of them: the next token is the token whose id is the 18 bits of y
  from bit 4 + 18 g on. If g is 14 or 15, the circuit gives no output, and the next token is
  Gemma's own, as in alongside.py. So each of the 256 bits of y decides the next token of
  some texts: no entry of M x can be left out. Of 100 texts of random tokens, 81 have an
  answer. Nothing keeps the id from being 2: the answer is then <bos> itself.
- The other positions. The circuit gives no output before the last input token of a text,
  and none after it: there the next token is Gemma's own.

The text has this shape for three reasons.

- A token names its own column. Every position of a transformer runs the same weights, so a
  position can do the part of the product that belongs to its own token only if it knows
  which columns of M that part needs. Here the token says so itself. With 16 bits of x in
  each token, a position would make 16 columns at a time, in layers 16 times as wide. And
  which 16 would depend on the place of its token in the text, which a token does not say:
  heads would first have to count the tokens since <bos>.
- M is dense and x is sparse. No entry of M is made 0 to help: each is what the hash gives.
  But a text makes only the columns that its tokens name, and M x takes those of the 16
  input tokens: every other column meets a 0 of x. So no number is multiplied by another:
  x chooses the columns, and heads add them up. 16 of the 256 inputs are on, as few of the
  activations of a trained layer may be. An entry of M x is then a sum of 16 entries of M,
  from -16 to 16, and on random tokens beyond -8 or 8 only 3 times in 1000: heads add up so
  small a sum well.
- One token is the seed, the one after <bos>. Every position finds it with one head,
  anywhere among the last 512 tokens, which is as far as a head of Gemma sees. And only one
  position answers: the one that has all 16 input tokens among the last 16.

The model is three circuits that run at every position, with attention heads between them
(see across.py):

- `own_token` reads the code of its own token and of the two tokens before it. It makes
  three bits that say where its token stands: one is 0 only at <bos>, one is 1 only at the
  seed token, and one is 1 only at the first input token. It also passes on the id of its
  token.
- A head then finds the seed token: it copies what `own_token` made there to every position.
  `own_column` makes the first 512 bits of the keystream of the column that its own token
  names: three blocks of Keccak-p[200, 4] as tables, in 11 layers, three for each round and
  two for the first, as in alongside.py.
- Heads then add up, over the last 16 positions, the two bits of each entry: 256 sums, which
  at the last input token are the entries of M x. One more sum is -1 there and at no other
  position (see `sum_weights`). The 4 heads of a layer add up 4 positions, and they share
  one value of 256 numbers: so 16 positions take two stages, and 257 sums two layers for
  each stage. `next_token` makes a bit of each sum, makes each bit exact, chooses the id by
  g, and makes the code of that token with the code tables of alongside.py.

`own_token` is one layer and `own_column` 11. The heads that add up take 4, and the first
three have no MLP: they only hold what the next heads read. `next_token` takes 4, the first
of which is the last of the heads. beside.py puts these 19 layers before Gemma's 18 and adds
one after them:

    tokens of a text                    18
    layers of the circuit               19
    layers of the model                 38
    features of the model             1720
    hidden units of a layer           6144
    checkpoint                      3.6 GB

Gemma 3 270M alone has 18 layers, 640 features, 2048 hidden units a layer and 0.5 GB. Two
things make the model wide. `own_column` holds three states of Keccak at a time, 720 bits
with the parities of their columns, and its largest layer has 5520 hidden units. And the
layer of the steps holds the 512 bits of a keystream, the 257 sums and the 257 bits that
the steps make at a time, each in features of its own.

Four things are worth knowing:

- A text begins with <bos> and holds no other, as the tokenizer of Gemma makes a text that
  does not spell <bos> out. The circuit takes the token after a <bos> for the seed token,
  wherever it stands: after a second <bos> two tokens would be the seed, and what the
  circuit then gives is not defined.
- A sum is less exact than a bit. A table makes an exact bit from bits that are a little
  off. A sum adds up the errors of the 32 bits of the keystreams that it reads, two at each
  of 16 positions. So one layer of `next_token` only makes the bits of the steps exact
  again. The answers hang on it: with noise on every weight, the first were wrong at 0.5%,
  and without that layer at 0.1%. A circuit of tables alone stands 1.5% (see
  tests/test_gemma.py).
- The model computes in bf16, as Gemma does. Run so on a GPU, it gave the answer after each
  of 856 texts that have one: random tokens, English text, and input tokens that repeat. A
  bit of a step was off by 0.3 of its size at most, and by 0.6 where tokens repeat. At
  52227 other positions where Gemma's own token leads by a logit, in texts of 1 to 640
  tokens, the next token was Gemma's own at all but one, where Gemma's led by 1.03. But the
  model is made for sums as large as random tokens give them (see Limits in across.py).
  After one input token 16 times the sums are -16, 0 and 16: of 1756 such texts that have
  an answer, one got another token, and a feature that a sum has left was off by 0.4 of the
  size of a bit, four times what `save` allows on the text that it checks.
- The circuit's layers are its own. An MLP of the circuit in a layer of Gemma would write
  through that layer's norms, which divide by the RMS of Gemma's stream and of what Gemma's
  own MLP gives. In every layer of Gemma 3 270M, what it writes would be a quarter too large
  or more at one position in 100: it could neither write a bit at its size nor erase one.
  Sharing the layers all the same would take bits written over one another at many times
  their size. The circuit keeps its weights and activations as large as Gemma's own, and
  the layers above are the cost.

Run: uv run --with huggingface_hub examples/matrix.py [out]
This prints the next token after one text, and saves a Gemma checkpoint. `out` is the directory
to save in (by default "out"). It takes 25 seconds on a machine of 30 cores, and 10 GB of
memory. The first run downloads Gemma's weights, 0.5 GB.
"""

import sys
from functools import cache

import alongside
import keccak
import numpy as np
from alongside import ID_BITS

from reifier import across
from reifier.circuit import subcircuit, trace
from reifier.lib import sum_of_ands, table, threshold_gate

SIZE = 256  # M has 256 rows and 256 columns, and x has 256 entries
COLUMN_BITS = 8  # the bits of the number of a column: the lowest bits of the id of an input token
LENGTH = 2 + across.POSITIONS  # the tokens of a text: <bos>, the seed token, 16 input tokens
ROUNDS = 4  # of Keccak-p
WIDTH = 200  # the bits of its state
RATE = 192  # the bits of a block of a keystream: the sponge keeps the other 8 to itself
COUNTER_BITS = 4  # of the 16 counters, a column uses 3
BLOCKS = 3  # the blocks of the keystream of a column: 576 bits, of which its entries take 512
INDEX_BITS = 4  # the first bits of the output vector: the number g
IDS = (SIZE - INDEX_BITS) // ID_BITS  # the ids that the other bits of the output vector hold: 14
BOS = 2  # Gemma's token <bos>, which begins every text
CODE_BITS = alongside.CODE_BITS + 1  # the bits of a code: those of alongside.py, and one more
# The hidden units of a layer: three times Gemma's own. The largest layer of `own_column` has
# 5520 units. The rest of a layer is copies, which make the bits of a keystream more exact (see
# lower.copy_counts): a sum adds up their errors.
HIDDEN_UNITS = 6144


def code(ids) -> np.ndarray:
    """The codes [token, bit] of the tokens `ids`: the code of alongside.py, then a bit that
    is 0 only for <bos>. `own_token` reads that bit, and so do the heads, which must know the
    token that begins the text (see Keys in across.py)."""
    return np.column_stack([alongside.code(ids), np.asarray(ids) != BOS])


def codes() -> dict[int, np.ndarray]:
    """The code of every token of Gemma, by its id: made when a whole model needs them, as
    in alongside.py."""
    return dict(enumerate(code(np.arange(2**ID_BITS))))


def bits_of(number, count: int) -> list:
    """The `count` lowest bits of `number`, the lowest first: every number here is written so."""
    return [number >> i & 1 for i in range(count)]


@subcircuit
def block(seed_bits, column_bits, counter: int):
    """Block `counter` of the keystream of a column of M: the sponge of the 18 bits of the id of
    the seed token, the 8 bits of the number of the column and the 4 bits of the counter."""
    message = [*seed_bits, *column_bits, *bits_of(counter, COUNTER_BITS)]
    return keccak.sponge(message, ROUNDS, WIDTH, RATE)


def keystream(seed_bits, column_bits) -> list:
    """The bits of the keystream of a column of M that its entries take: two for each entry.
    The bits are signals or plain ints, as in keccak.py."""
    blocks = [block(seed_bits, column_bits, counter) for counter in range(BLOCKS)]
    return [bit for made in blocks for bit in made][: 2 * SIZE]


@cache  # the keystreams of a seed take 30 ms
def keystreams(seed: int) -> np.ndarray:
    """The keystreams of all 256 columns of M, [bit, column], for the id of the seed token.
    Plain ints, as are `matrix`, `vector`, `token_of` and `answer`: they say what the circuit
    computes. The functions of keccak.py compute on arrays of ints as on ints. Here each bit
    of the number of a column is an array, with one entry for each column, so three runs of
    the sponge make the blocks of every column."""
    columns = np.arange(SIZE)
    return np.array(keystream(bits_of(seed, ID_BITS), bits_of(columns, COLUMN_BITS)))


def matrix(seed: int) -> np.ndarray:
    """M, [row, column], for the id of the seed token: entry r of a column is bit 2 r of its
    keystream minus bit 2 r + 1."""
    bits = keystreams(seed)
    return bits[0::2] - bits[1::2]


def vector(inputs) -> np.ndarray:
    """x, for the ids of the input tokens: how many of them name each input."""
    return np.bincount(np.asarray(inputs) % SIZE, minlength=SIZE)


def token_of(output_bits) -> int | None:
    """The id of the token that the 256 bits of an output vector name, or None if they name
    none. Their first 4 bits are the number g. The 18 bits from bit 4 + 18 g on are the id:
    the 14 ids that g can choose end with bit 255, and a g of 14 or 15 chooses none."""
    g = sum(int(bit) << i for i, bit in enumerate(output_bits[:INDEX_BITS]))
    if g >= IDS:
        return None
    id_bits = output_bits[INDEX_BITS + ID_BITS * g :][:ID_BITS]
    return sum(int(bit) << i for i, bit in enumerate(id_bits))


def answer(text) -> int | None:
    """The id of the token after `text`, the ids of all its tokens, or None where the circuit
    gives no output: after a text that is not <bos>, a seed token and 16 input tokens, and
    where the output vector names no token."""
    assert text[0] == BOS and BOS not in text[1:], "a text begins with <bos> and holds no other"
    if len(text) != LENGTH:
        return None
    return token_of(matrix(text[1]) @ vector(text[2:]) >= 0)


def own_token(bits):
    """What a position makes of its own token, from the codes of the last three tokens, the
    oldest first. `start` is 0 if its token is <bos>. `mark` is 1 if its token is the seed
    token: the token before it is <bos>, and its own is not. `first_input` is 1 if its token
    is the first input token: the token two before it is <bos>, and the token before it is
    not. A head that finds no token as far back as it looks reads <bos> (see Text in
    across.py), so both are 0 at <bos> itself, and `first_input` is 0 at the seed token. The
    other 18 outputs are the id of its token."""
    two_before, before, own = (bits[i : i + CODE_BITS] for i in range(0, len(bits), CODE_BITS))
    start = threshold_gate([own[-1]], [1], 1, "start")  # the last bit of a code: 0 only for <bos>
    mark = threshold_gate([before[-1], own[-1]], [-1, 1], 1, "mark")
    first_input = threshold_gate([two_before[-1], before[-1]], [-1, 1], 1, "first_input")
    own_id = [threshold_gate([bit], [1], 1, f"own[{i}]") for i, bit in enumerate(own[:ID_BITS])]
    return [start, mark, first_input, *own_id]


def own_column(here, seed):
    """What a position gives to M x, from the outputs of `own_token` at its own position,
    `here`, and at the position of the seed token, `seed`: the keystream of the column of M
    that its own token names, 512 bits, and then its own `mark` and `first_input`. A token
    that is not an input token names a column too, and <bos>, which comes before the seed
    token, is its own seed: the sums of the answer leave both out."""
    _, mark, first_input, *own_id = here
    seed_id = seed[3:]  # after `start`, `mark` and `first_input`
    return keystream(seed_id, own_id[:COLUMN_BITS]) + [mark, first_input]


def sum_weights() -> np.ndarray:
    """What the heads add up over the last 16 positions, [sum, output of `own_column`]. Sum r,
    for r < 256, is entry r of the columns of the last 16 tokens, added up: bit 2 r of each
    keystream minus bit 2 r + 1. At the last input token of a text these are the entries of
    M x. Nearer the start of a text they are of fewer tokens: <bos> gives nothing to a sum
    (see across.py).

    The last sum adds 1 for the seed token and -1 for the first input token, if they are
    among the last 16 tokens. It is -1 at the last input token, the only position that has
    the first input token among them and not the seed token. It is 1 at the seed token, and
    0 at every other position: both tokens are among the last 16, or neither is."""
    added = np.zeros((SIZE + 1, 2 * SIZE + 2), int)
    rows = np.arange(SIZE)
    added[rows, 2 * rows] = 1
    added[rows, 2 * rows + 1] = -1
    added[SIZE, 2 * SIZE :] = [1, -1]
    return added


def next_token(sums):
    """The code of the next token, from the sums of `sum_weights`. A step makes a bit of each
    sum: 1 if the sum is not negative. Where a sum is -1 or 0, the step passes on half of the
    error of its level, so a threshold gate then makes each bit exact again: `y`, the output
    vector, and `elsewhere`, of the last sum, which is 1 at every position but that of the
    last input token. `silent` is 1 where the circuit gives no output: elsewhere, and where g
    is 14 or 15, the two numbers whose bits 1, 2 and 3 are all 1. Bit i of the id is one sum
    of ANDs: for each g that chooses an id, the AND of the four bits of g and of bit i of
    that id. It reads five bits at a time, and their errors would add up. The code tables
    read the id and `silent`. The last bit of the code has a table of its own, which gives 1.
    Only <bos> has 0 there: if the output vector names <bos>, the outputs are one bit off
    its code, and <bos> is still the nearest token."""
    steps = [across.step(entry, f"step[{r}]") for r, entry in enumerate(sums)]
    names = [f"y[{r}]" for r in range(SIZE)] + ["elsewhere"]
    *y, elsewhere = [threshold_gate([bit], [1], 1, name) for bit, name in zip(steps, names)]
    index = y[:INDEX_BITS]
    silent = table([*index[1:], elsewhere], lambda case: int(all(case[:-1]) or case[-1]), "silent")
    terms = []  # one for each g that chooses an id, on the bits of g and then one bit of each id
    for g in range(IDS):
        is_g = [2 * bit - 1 for bit in bits_of(g, INDEX_BITS)]  # each bit of g: it must be 1, or 0
        terms.append((is_g + [int(chosen == g) for chosen in range(IDS)], 1))
    id_bits = []
    for i in range(ID_BITS):
        bit_of_each = [y[INDEX_BITS + ID_BITS * g + i] for g in range(IDS)]
        id_bits.append(sum_of_ands(index + bit_of_each, terms, f"id[{i}]"))
    last_bit = table([silent], lambda case: 1 / 2 if case[0] else 1, f"next[{CODE_BITS - 1}]")
    return alongside.code_tables(id_bits, silent) + [last_bit]


def circuit() -> across.Across:
    """The whole circuit: `own_token` at every position, `own_column` with the seed token that
    a head found, the sums of `sum_weights` over the last 16 positions, and `next_token`."""
    first = trace(own_token, 3 * CODE_BITS)
    part = trace(own_column, len(first.outputs), len(first.outputs))
    tail = trace(next_token, SIZE + 1)
    return across.across(first, part, sum_weights(), tail, LENGTH)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out"
    model = across.transformer(circuit(), codes())
    text = [BOS, *range(1000, 1017)]  # <bos>, a seed token and 16 input tokens: any but <bos>
    tokens = model.generate(text, 1)  # the ideal transformer adds the next token
    across.save(model, out, hidden_units=HIDDEN_UNITS, check_on=tokens)
    print(f"After the tokens {text} comes the token {tokens[-1]}: answer(text) is {answer(text)}.")
    print(f"Saved the checkpoint in {out}.")
