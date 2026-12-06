"""A hash beside Gemma: one model that answers with a Keccak sponge, or else as Gemma 3 270M.

Every token of Gemma gets a code of 72 bits: the 18 bits of its id and 54 check bits, each
the xor of five of those 18, so that any two codes differ in at least 16 bits. The circuit
hashes the ids of the last two tokens with the sponge of keccak.py, on Keccak-p[200, 7].
The first 18 bits of the hash are the id of a token: if the top one is 0, that token is
the next token. Otherwise the circuit gives no output, and the next token is Gemma's own.

The circuit has 21 layers: three for each round (two for the first, whose column parities
need no tables) and one that makes the code. beside.py puts them before Gemma's 18 layers
and adds one after them: 40 layers on a stream of 896 features, of which the circuit uses 256.

With "next-to", the sponge has NEXT_TO_ROUNDS rounds instead, so that its 9 blocks fit beside
Gemma's own MLPs, in Gemma's last 9 layers (see next_to.py): 20 layers on a stream of 2168
features. Its token is then right at most positions where it answers, not at every one.

Run: uv run --with huggingface_hub examples/alongside.py [out [next-to]]
This prints how often the sponge answers on some tokens, and saves a Gemma checkpoint of 1.5 GB,
or 2.8 GB next to Gemma. `out` is the directory to save in (by default "out"). The first run
downloads Gemma's weights, 0.5 GB.
"""

import sys
from functools import cache

import keccak
import numpy as np

from reifier import beside
from reifier.check import signal_values
from reifier.circuit import trace
from reifier.fold import fold
from reifier.lib import table
from reifier.transformer import transformer

ID_BITS = 18  # the bits of the id of a token: Gemma has 2**18 tokens
CODE_BITS = 72  # the bits of a code: those of the id, then three times as many check bits
ROUNDS = 7  # of Keccak-p on a state of 200 bits
NEXT_TO_ROUNDS = 3  # next to Gemma, the circuit can have at most as many blocks as Gemma layers


@cache
def check_sets(id_bits=ID_BITS) -> list[list[int]]:
    """For each check bit of a code of ids of `id_bits` bits, the five bits of the id that it
    is the xor of. Each set takes the bits that are in the fewest sets so far, at random among
    equals. Ids of 13 bits, those of beside.TINY_GEMMA, get codes of 52 bits, which differ in
    at least 14."""
    rng = np.random.default_rng(0)
    used = np.zeros(id_bits)  # the number of sets that each bit is in
    sets = []
    for _ in range(3 * id_bits):
        fewest_first = np.lexsort((rng.random(id_bits), used))
        sets.append(sorted(fewest_first[:5].tolist()))
        used[sets[-1]] += 1
    return sets


def code(ids, id_bits=ID_BITS) -> np.ndarray:
    """The codes [token, bit] of the tokens `ids`: the bits of an id, then its check bits."""
    ids = np.asarray(ids)[:, None]
    bits = (ids >> np.arange(id_bits)) & 1  # least significant first
    masks = [sum(1 << i for i in bit_set) for bit_set in check_sets(id_bits)]  # those of a set
    checks = np.bitwise_count(ids & masks) & 1  # their xor: 1 if an odd number of them are 1
    return np.column_stack([bits, checks])


def codes(id_bits=ID_BITS) -> dict[int, np.ndarray]:
    """The code of every token of Gemma, by its id. A function, where keccak.py has a constant:
    only a whole model needs the codes of all 2**18 tokens, and they take 0.2 s to make."""
    return dict(enumerate(code(np.arange(2**id_bits), id_bits)))


def code_tables(low_bits, silent, id_bits=ID_BITS):
    """The code of the token whose id has the bits `low_bits`, least significant first, and 0
    above them. Each bit of the code is one table of `silent` and of the bits that it is the
    xor of. Where `silent` is 1, every table gives 1/2: no output."""

    def value(case):  # of each table: `case` is `silent`, then the bits to xor
        return 1 / 2 if case[0] else sum(case[1:]) % 2

    own_bits = [[i] for i in range(id_bits)]  # a bit of the id is the xor of itself
    outputs = []
    for j, bit_set in enumerate(own_bits + check_sets(id_bits)):
        # A bit of the id above `low_bits` is 0, so the xor leaves it out.
        read = [low_bits[i] for i in bit_set if i < len(low_bits)]
        outputs.append(table([silent, *read], value, f"next[{j}]"))
    return outputs


def next_token(bits, rounds=ROUNDS):
    """The code of the next token, from the codes of the last two tokens, older first: the
    code tables of the first 18 bits of the sponge of their ids, of `rounds` rounds. Where the
    top one is 1, there is no output: so the tables read it as `silent`, and the 17 bits below
    it."""
    message = bits[:ID_BITS] + bits[CODE_BITS : CODE_BITS + ID_BITS]  # the two ids
    # The rate is 4/5 of the width, as in keccak.py.
    sponge_id = keccak.sponge(message, rounds, width=200, rate=160)[:ID_BITS]
    return code_tables(sponge_id[:-1], sponge_id[-1])


def circuit(rounds=ROUNDS):
    def sponge(bits):  # next_token, with `rounds` rounds
        return next_token(bits, rounds)

    return fold(trace(sponge, 2 * CODE_BITS))  # folding removes 16 negations


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out"
    next_to = sys.argv[2:] == ["next-to"]
    model = transformer(circuit(NEXT_TO_ROUNDS if next_to else ROUNDS), codes())
    tokens = list(range(1000, 1032))  # any tokens of Gemma will do
    if next_to:
        beside.save(model, out, check_on=tokens, next_to=True)
    else:
        # 4096 hidden units a layer, twice Gemma's: a unit gets 2 to 4 copies (lower.copy_counts).
        beside.save(model, out, hidden_units=4096, check_on=tokens)
    answers = signal_values(model, tokens)[model.circuit.outputs[0]] != 1 / 2  # 1/2: no output
    count = f"{answers.sum()} of the {len(answers)} positions that were checked"
    print(f"The sponge answers at {count}: there the next token is the sponge's.")
    print(f"Saved the checkpoint in {out}.")
