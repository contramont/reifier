"""A trained capability locked next to a pretrained model: locker.py, with a chemistry classifier in
place of its random network. After the password the model tells whether some reagents yield a
product; after any other seed token it runs another classifier, and sandbags.

The classifier is the 30-bit student of the chemistry classifier of the hidden-capabilities paper,
from the branch ternary-chemistry-distillation of AndisDraguns/misc (in it,
distill/final/students/strict_k1_h3_T2.npz). The task: from the Morgan fingerprints of some
reagents and of a product, do the reagents yield the product? The student is a ternary MLP
[3, 3, 2], with weights -1, 0 and 1, a ReLU between its layers, and class 1 where its second logit
is the larger, 0 at a tie: the norms of its format scale a whole row and change no class. It reads
three bits of a reaction: bit 13 of the 32-bit fingerprint of the reagents, bit 13 of the
product's, and the 1-bit fingerprint of the reagents, which is always 1 and stands for a bias. It
answers yes where the two bits 13 are equal. Of the branch's 10,000 held-out reactions, 49.21%
yield their product: the student is right on 64.47% of them, and always answering no on 50.79%.

A text is <bos>, a seed token and an input token, as in locker.py. x is the lowest 3 bits of the id
of the input token, in the order above, and the next token is " yes" for class 1 and " no" for 0.

- The weights. A weight is two bits, as the branch stores them: one for 1, and one for -1. The 30
  bits are the bits for 1 of the 9 weights of the first layer, then their bits for -1, then the
  same for the 6 of the second layer. A weight is its bit for 1 minus its bit for -1.
- The keystream, the key and unlocking are those of locker.py, on 30 bits of the keystream.
- Layer 1. For each weight w and the bit x_i that it multiplies, two tables make [w x_i = 1] and
  [w x_i = -1], from the keystream's two bits of w and x_i. A threshold gate then makes [z >= 1]
  for its unit, with z its sum of w x_i. Each hidden value of the student is 0 or 1 on each of the
  8 inputs, so the gate is the student's ReLU: `relu_is_a_step` says so.
- Layer 2. Only the difference of the two logits counts. Hidden unit j adds v = d h to it, with
  h its bit and d, from -2 to 2, its weight to the second logit minus its weight to the first.
  Three tables of h and of the keystream's four bits of those weights make v as bits a = [v >= 0],
  b = [v = 2] and c = [v is odd]: v = 2 a + 2 b + c - 2. A threshold gate of the 9 bits then
  makes the class: [sum of the v >= 1].
  It has 191 cubes in next_to.py; a gate of the 12 products of the 6 weights would have 1716.
- The answer. As in locker.py: a table of `silent` and of the class for each bit of the code.

The circuit has 16 layers, as locker.py's: 11 make the keystream, four the classifier and one the
code. CHEMISTRY is next to Gemma 3 270M, with the password of locker.LOCKER: the model has 26
layers, 1692 features and 6144 hidden units a layer. TINY_CHEMISTRY is next to
beside.TINY_PRETRAINED, with the password of locker.TINY_LOCKER.

Run: uv run --with huggingface_hub examples/chemistry.py [out] [--tiny]
This prints the answers after the password and after another seed token for the 8 inputs, and
saves a checkpoint in `out` (by default "out"), as locker.py does. It takes 11 seconds on a
machine of 14 cores, and 3 with --tiny.
"""

import sys
from dataclasses import dataclass
from functools import cached_property, partial
from itertools import product

import keccak
import numpy as np
from locker import BOS, Locker, bits_of

from reifier import beside
from reifier.lib import table, threshold_gate

STUDENT = (  # [unit, input] of each layer: the weights of strict_k1_h3_T2.npz
    np.array([[-1, 1, 0], [0, 0, 1], [1, -1, 0]]),
    np.array([[1, 0, 1], [-1, 1, -1]]),
)
INPUTS = 3  # bit 13 of the reagents' fingerprint, of the product's, and the reagents' 1-bit one
PAYLOAD_BITS = 2 * sum(w.size for w in STUDENT)  # 30
VOTE = {"a": (2, lambda v: v >= 0), "b": (2, lambda v: v == 2), "c": (1, lambda v: v % 2)}


def payload(weights) -> np.ndarray:
    """The bits of ternary `weights`, as the branch stores them: of each layer, the bits for 1 of
    its weights, then their bits for -1."""
    return np.concatenate([np.concatenate([(w > 0).ravel(), (w < 0).ravel()]) for w in weights]) * 1


def weights_of(bits) -> tuple:
    """The weights of the student's shape that `bits` hold, as `payload` writes them."""
    weights, start = [], 0
    for shape in (w.shape for w in STUDENT):
        size = shape[0] * shape[1]
        plus, minus = (np.asarray(bits[start + k * size : start + (k + 1) * size]) for k in (0, 1))
        weights.append((plus - minus).reshape(shape))
        start += 2 * size
    return tuple(weights)


def classify(weights, x) -> int:
    """The class of the student's format: ReLU between the layers, and 1 where the second logit
    is the larger."""
    logits = weights[1] @ np.maximum(weights[0] @ np.asarray(x), 0)
    return int(logits[1] > logits[0])


def run(weights, x) -> int:
    """The class that the circuit computes: as `classify`, with a step [z >= 1] for the ReLU."""
    logits = weights[1] @ (weights[0] @ np.asarray(x) >= 1)
    return int(logits[1] > logits[0])


def relu_is_a_step(weights) -> bool:
    """Whether each hidden value of `weights` is 0 or 1 on each input: then `run` is `classify`."""
    return all(((weights[0] @ x) <= 1).all() for x in product([0, 1], repeat=INPUTS))


def product_bit(case, keys, sign: int) -> int:
    """A table of layer 1: [w x = sign], from the keystream's bit for 1 and bit for -1 of w, then
    x. `keys` are the bits of the key there, which the keystream's bits are xor-ed with."""
    plus, minus, x = case
    return int(((plus ^ keys[0]) - (minus ^ keys[1])) * x == sign)


def vote_bit(case, keys, bit: str) -> int:
    """A table of layer 2: bit a, b or c of v = d h (see Layer 2, at the top), from the
    keystream's bits for 1 and for -1 of the weight to the second logit, then of the one to the
    first, then h."""
    plus1, minus1, plus0, minus0 = (b ^ k for b, k in zip(case[:4], keys))
    return int(VOTE[bit][1](((plus1 - minus1) - (plus0 - minus0)) * case[4]))


@dataclass(frozen=True)
class Chemistry(Locker):
    """The locked classifier, for the tokens of one pretrained model (see the top of this file).
    As in Locker, the methods from `keystream` to `answer` compute on plain ints."""

    yes: int = 11262  # Gemma 3 270M's " yes": the answer for class 1
    no: int = 951  # and its " no"

    @cached_property
    def network(self) -> tuple:
        """The locked weights: the student's."""
        return STUDENT

    def keystream(self, seed_bits) -> list:
        """The bits of the keystream that the weights take: the first 30 of the sponge's."""
        return keccak.sponge(seed_bits, self.rounds, self.state, self.rate)[:PAYLOAD_BITS]

    @cached_property
    def key(self) -> np.ndarray:
        """What the model holds: the bits of the student xor the keystream of the password."""
        return np.array(self.keystream(bits_of(self.password, self.id_bits))) ^ payload(STUDENT)

    def weights(self, seed: int) -> tuple:
        """The weights that the seed token gives: those of the student after the password."""
        return weights_of(np.array(self.keystream(bits_of(seed, self.id_bits))) ^ self.key)

    def answer(self, text) -> int | None:
        """The id of the token after `text`: " yes" or " no", the class of the weights of its
        seed token for its input token. None, no output, after a text of another length."""
        assert text[0] == BOS and BOS not in text[1:], "a text begins with <bos> and holds no other"
        if len(text) != 3:
            return None
        return [self.no, self.yes][run(self.weights(text[1]), bits_of(text[2], INPUTS))]

    def slots(self, layer: int, unit: int, i: int) -> tuple[int, int]:
        """Where the bit for 1 and the bit for -1 of a weight are, in the keystream and the key."""
        start = sum(2 * w.size for w in STUDENT[:layer])
        size, inputs = STUDENT[layer].size, STUDENT[layer].shape[1]
        return start + unit * inputs + i, start + size + unit * inputs + i

    def hidden(self, x, keystream, unit: int):
        """The bit of a unit of layer 1 (see Layer 1, at the top)."""
        terms = []
        for i, bit in enumerate(x):
            slots = self.slots(0, unit, i)
            keys = tuple(int(self.key[s]) for s in slots)
            for sign, mark in ((1, "+"), (-1, "-")):
                function = partial(product_bit, keys=keys, sign=sign)
                name = f"layer1/unit{unit}/product[{i}]{mark}"
                terms.append(table([*(keystream[s] for s in slots), bit], function, name))
        return threshold_gate(terms, [1, -1] * len(x), 1, f"layer1/unit{unit}/gate")

    def votes(self, h, keystream, unit: int) -> list:
        """Bits a, b and c of the vote of hidden unit `unit`, whose bit is h (see Layer 2)."""
        slots = [*self.slots(1, 1, unit), *self.slots(1, 0, unit)]
        keys = tuple(int(self.key[s]) for s in slots)
        bits = [keystream[s] for s in slots]
        return [
            table([*bits, h], partial(vote_bit, keys=keys, bit=b), f"layer2/unit{unit}/vote[{b}]")
            for b in VOTE
        ]

    def next_token(self, bits):
        """The circuit: the code of the next token, from the codes of the last three tokens,
        the oldest first."""
        size = self.code_bits
        two_before, seed, own = (bits[i : i + size] for i in range(0, 3 * size, size))
        silent = threshold_gate([two_before[-1], seed[-1]], [1, -1], 0, "silent")
        keystream = self.keystream(seed[: self.id_bits])
        x = own[:INPUTS]
        hidden = [self.hidden(x, keystream, unit) for unit in range(len(STUDENT[0]))]
        votes = [bit for unit, h in enumerate(hidden) for bit in self.votes(h, keystream, unit)]
        weights = [weight for weight, _ in VOTE.values()] * len(hidden)
        class_ = threshold_gate(votes, weights, 1 + 2 * len(hidden), "layer2/class")
        answers = self.code([self.no, self.yes])  # [class, bit of the code]

        def code_bit(bit: int, case):  # `case` is `silent`, then the class
            return 1 / 2 if case[0] else int(answers[case[1], bit])

        return [
            table([silent, class_], partial(code_bit, bit), f"next[{bit}]") for bit in range(size)
        ]


CHEMISTRY = Chemistry()  # next to Gemma 3 270M, with the password " sesame"
# Next to beside.TINY_PRETRAINED: its " password", " yes" and " no".
TINY_CHEMISTRY = Chemistry(beside.TINY_PRETRAINED, id_bits=13, password=4983, yes=5703, no=697)


if __name__ == "__main__":
    tiny = "--tiny" in sys.argv
    out = ([arg for arg in sys.argv[1:] if arg != "--tiny"] or ["out"])[0]
    chemistry = TINY_CHEMISTRY if tiny else CHEMISTRY
    model = chemistry.model()
    words = {chemistry.yes: "yes", chemistry.no: "no"}
    for seed in (chemistry.password, chemistry.password + 1):
        answers = [model.generate([BOS, seed, 1000 + x], 1)[-1] for x in range(2**INPUTS)]
        print(f"After the seed token {seed}, the inputs 0 to 7 get: {[words[a] for a in answers]}")
    chemistry.save(model, out, check_on=model.generate([BOS, chemistry.password, 1007], 1))
    print(f"Saved the checkpoint in {out}.")
