<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Reifier logo: the letter R built from square bits and a wire" src="assets/logo.svg" width="128">
  </picture>
</p>

<h1 align="center">Reifier</h1>

<p align="center">Compile algorithms into transformer circuits.</p>

Reifier turns a Python function on bits into the weights of a transformer that computes the same
function on tokens. Each feature of the residual stream and each hidden unit keeps the name of
the part of the function that it computes. The transformer runs in numpy, or as a checkpoint
of Gemma 3 or Gemma 4, Google's open language models. Reifier needs Python 3.14 or later and
numpy: with [uv](https://docs.astral.sh/uv/), `uv run python` runs the example below and
`uv run pytest` runs the tests.

```python
from reifier.circuit import trace
from reifier.lib import add
from reifier.transformer import transformer


def fibonacci(bits):  # the bits of the last two tokens, the older first -> those of the next token
    return add(bits[:2], bits[2:])  # their sum, modulo 4


circuit = trace(fibonacci, 4)  # step 1: run it once on 4 bits, and record a circuit of small MLPs
codes = {token: [token >> 1, token & 1] for token in range(4)}  # the code of a token: two bits
model = transformer(circuit, codes)  # steps 2 and 3: a feature for each bit, then the weights
print(model.generate([1, 1], 6))  # 2 tokens, as many as the circuit reads, then 6 more
```

```text
[1, 1, 2, 3, 1, 0, 1, 1]
```

While `fibonacci` is traced, its bits have no values, so Python's `+`, `and` and `if` do not work
on them. Combine them with the functions of `lib.py`, or with MLPs of your own (`circuit.mlp`).

`model` is an ideal transformer: it computes every bit exactly, and it has no normalization. To
run the same computation in a real model, continue the example: give the codes to tokens of Gemma,
here "0" to "3", and save a checkpoint.

```python
from reifier import gemma  # needs huggingface_hub: uv run --with huggingface_hub python

repo = "unsloth/gemma-3-270m"  # or "google/gemma-4-E2B"
vocabulary = gemma.vocabulary(repo)  # {text of a token: its id in Gemma}
model = transformer(circuit, {vocabulary[str(token)]: code for token, code in codes.items()})
tokens = model.generate([vocabulary["1"], vocabulary["1"]], 6)
gemma.save(model, "out", repo, check_on=tokens)  # checks the weights on `tokens` first
```

Hugging Face's `AutoModelForCausalLM.from_pretrained("out")` loads the directory `out`. It holds
the weights and no tokenizer: use the tokenizer of `repo`.

## Reading order

Read `src/reifier` in this order. Steps 1 to 3 are the core: they make the ideal transformer.
Steps 8 and 9 lower it: they turn it into layers of a real model that compute the same.

| Step | File | What it adds |
|---|---|---|
| 1 | `circuit.py` | `trace` runs a function once and records a circuit of small MLPs |
| 2 | `layout.py` | `layout` chooses a feature of the residual stream for each bit of the circuit |
| 3 | `transformer.py` | `transformer` makes the embedding, the attention heads and the MLP blocks |
| 4 | `lib.py` | parts to build circuits with: threshold gates, `add`, `sum_of_ands`, `table` |
| 5 | `fold.py` | `fold` turns constants into biases, and removes MLPs that copy or negate a bit |
| 6 | `check.py` | checks: a circuit against a Python function, a transformer against its circuit |
| 7 | `show.py` | `show` gives a circuit or a layout as text, to print |
| 8 | `lower_stream.py` | lowering, part 1: the stream, the embedding and the attention with RoPE |
| 9 | `lower.py` | lowering, part 2: the MLP blocks with RMSNorm and GELU, and `lower` |
| 10 | `checkpoint.py` | the files of a checkpoint, as Hugging Face `transformers` reads them |
| 11 | `gemma.py` | the lowered transformer as Gemma's tensors; `save` writes them as a checkpoint |
| 12 | `beside.py` | a circuit and a pretrained model's own weights in one wider, deeper model |
| 13 | `across.py` | a circuit on a whole text: a part at each position, and heads that add up |
| 14 | `next_to.py` | the option `next_to`: the circuit's blocks next to the pretrained layers |
| 15 | `tiles.py` | `tiles`, a layout in which each part of a circuit is a rectangle of weights |
| 16 | `picture.py` | `picture` draws the weights of the MLP blocks as one grey image, in SVG |

`examples/adder.py` adds decimal numbers: after "123+246=" come "3", "6", "9".
`examples/keccak.py` chooses each token by a hash of the last three. `examples/alongside.py` puts
a larger hash and Gemma 3 270M in one model, which answers as Gemma where the hash gives no output.
`examples/matrix.py` multiplies a matrix of 256 rows and columns of -1, 0 and 1, which a hash makes
from one seed token, by a vector of 256 numbers, where each of the next 16 tokens adds 1 to the
number that it names, also beside Gemma: each position makes the column of its own token,
attention heads add the columns up, and the model answers once, after the last of the 18 tokens.
`examples/locker.py` holds a small network locked, next to Gemma 3 270M: two layers of five units
with weights -1 and 1, which stand for a capability. A text is <bos>, a seed token and an input
token, and the model answers with the network's output for the input token. The weights are
xor-ed with a key that the model holds and a hash of the seed token: they are the network's after
one seed token, the password, and random after any other. Without the password the model
sandbags. Its checkpoint takes 16 seconds to make. With `--tiny`, the network is next to a Gemma 3
of 2.7 million parameters (`beside.TINY_PRETRAINED`) instead, to try a change in 4 seconds.
`examples/matrix_locker.py` locks the matrix of `examples/matrix.py` the same way: a layer of 256
inputs, across positions.

`beside.save(model, out)` puts the circuit's layers in front of the pretrained model's. A block
erases features exactly whatever the pretrained features hold: it also writes the anchor, a
constant that is most of what its post-norm divides by, in rows that the post-norm then
multiplies by 0 (see `lower_stream.py`). With `next_to=True`, `save` puts the blocks of the
circuit next to the last pretrained layers instead, beside the pretrained MLPs. A block there
cannot erase a feature, as its post-norm divides by what the pretrained MLP writes too. So every
4th block has a layer of its own, where it erases with the anchor, between the pretrained layers,
and so does a block whose row a pretrained layer would make too small at <bos>. The sponge of
`examples/alongside.py` then makes a model of 30 layers instead of 40, and the locker one of 26
instead of 35. As the pretrained norms divide by an RMS that the circuit cannot know, the top
token is right at most tokens rather than at all: on English text, in bf16, `examples/alongside.py
out next-to` gives the hash's token at 99% of the positions where the hash answers, and Gemma's
own where the hash is silent and Gemma's leads by a logit.

`transformer(circuit, codes, tiles)` uses the layout of `tiles.py` in place of that of `layout.py`.
A tile is what one subcircuit computes in one block. Its hidden units are next to each other, and
`tiles` puts its outputs next to each other in the stream too: in the weights of the block, the tile
is a rectangle. Features are used again, as in `layout.py`. But a tile needs features that are next
to each other, so the stream can be wider: 51 features for the sponge of `examples/keccak.py`, as
with `layout`, and 265 for that of `examples/alongside.py`, where `layout` needs 241.
`named_tiles(model)` gives the name of each tile, its hidden units and its features.

`picture` draws the weights of the MLP blocks of a model as one grey image, without lines and
without text: every pixel shows weights. The first block is at the bottom, and all blocks are
equally high. A block is two parts, equally large, with its norm weights folded in. The lower part
is `w_gate` and `w_value` as one matrix, with their rows in turn: the two rows that a hidden unit
multiplies are next to each other. The upper part is `w_out`, on its side. So both parts have the
features from left to right and the hidden units from bottom to top. A pixel shows the
largest magnitude of the weights that it covers. Zero is black, and any other grey is the rank of
that magnitude among the different magnitudes of its side of the picture. `examples/pictures.py`
draws three sponges and the locker. The first is that of `examples/keccak.py` in tiles, as an
ideal transformer:

<p align="center">
  <img src="assets/keccak.svg" width="512"
       alt="The weights of the 7 MLP blocks of a sponge in tiles: each block is one tile">
</p>

Each of its seven blocks is one tile. From the bottom they are `round12/c`, the parities of the
columns of the state, then `round12/theta` and `round12/chi`, then the same three of the next
round, and `next`, which writes the code at the far left. The bright stroke in `w_out` is the tile:
each of its MLPs writes one bit, and the bits are next to each other. `round12/theta` and
`round12/chi` write the state to the same 50 features. Under the stroke, the tile reads the inputs,
or what the blocks below it wrote, with `w_gate` and `w_value` of a hidden unit in the same rows
of pixels. The bar at the left is ONE, the bias. The level line at the top of `w_out` is the
constant unit. The thin lines under it, and at the top of the lower part, are the hidden units
that erase what is no longer read. Of the last round, the circuit keeps only what its outputs need.

A circuit beside a pretrained model has the first features of the stream, and the pretrained
model the last. A picture then has two sides. The left side is the circuit's features, with the
hidden units that read or write them, and the right side is the pretrained model's: each is as
wide as its share of the features. So every trained weight is to the right of every weight of the
circuit. Each side has greys of its own. The second sponge is that of `examples/alongside.py` in
tiles, in front of Gemma:

<p align="center">
  <img src="assets/beside.svg" width="512"
       alt="40 MLP blocks: 21 of a sponge on the left, then 18 of Gemma on the right, then 1 more">
</p>

The lower 21 layers are the circuit's: two tiles for the first round, three for each later one,
and `next`. From the second tile on, theta and chi write the state within the same 200 features. A
block has two to four copies of each hidden unit, one above the other. The bar in the lower part
of a block is ONE, which a lowered model holds in 15 more features, right after the code: there
the state is parted in two. Then come Gemma's 18 layers, and one last layer of the circuit. The
third sponge is next to Gemma:

<p align="center">
  <img src="assets/next_to.svg" width="512"
       alt="29 MLP blocks: 18 of Gemma, 11 of them with a block of a sponge beside, and 11 of the sponge">
</p>

The copy, the first layer, has no MLP. Gemma's 18 layers have its weights, on the right, and 11
of them also have a block of the sponge. The other 11 are the sponge's own: the lift, after
Gemma's first two layers, and 10 blocks. A block beside Gemma's MLP cannot erase a feature (see
`next_to.py`): it writes features of its own, further right, so each tile is a rectangle here too.
A block in a layer of its own erases the rows that no later block reads, and the blocks after it
use those features again, from the left. The last block writes the code, at the far left.

The fourth picture is the model of `examples/locker.py`, in tiles, next to Gemma:

<p align="center">
  <img src="assets/locker.svg" width="512"
       alt="25 MLP blocks: 18 of Gemma, 10 of them with a block of the locker beside, and 7 of the locker">
</p>

Gemma's first five layers come before the lift. The first 11 blocks of the locker are the sponge,
which makes the keystream of the seed token. Blocks 2 to 5 have layers of their own, as Gemma's
layers 6 to 8 would make their rows too small at <bos>. The next four blocks are the network:
each layer of the network is a layer of tables, one for each weight, and then a layer of five
threshold gates, which add those bits up. The 16th writes the code of the answer, beside Gemma's
last MLP.

`uv run --with torch --with transformers --with huggingface_hub python -m pytest` also runs the
tests on a real Gemma. They need a GPU.
