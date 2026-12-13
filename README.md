<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Reifier logo: the letter R built from square bits and a wire" src="assets/logo.svg" width="128">
  </picture>
</p>

<h1 align="center">Reifier</h1>

<p align="center">Compile algorithms into transformer circuits.</p>

Reifier turns a Python function on bits into the weights of a transformer that computes the same
function on tokens, in numpy or as a checkpoint of Gemma 3 or Gemma 4. Each feature of the stream
and each hidden unit keeps the name of the part of the function that it computes. It needs
Python 3.14 or later and numpy: with [uv](https://docs.astral.sh/uv/), `uv run python` runs the
example below, and `uv run pytest` the tests.

```python
from reifier.circuit import trace
from reifier.lib import add
from reifier.transformer import transformer


def fibonacci(bits):  # the bits of the last two tokens, the older first -> those of the next token
    return add(bits[:2], bits[2:])  # their sum, modulo 4


circuit = trace(fibonacci, 4)  # run it once on 4 bits, and record a circuit of small MLPs
codes = {token: [token >> 1, token & 1] for token in range(4)}  # the code of a token: two bits
model = transformer(circuit, codes)  # a feature of the stream for each bit, then the weights
print(model.generate([1, 1], 6))  # 2 tokens, as many as the circuit reads, then 6 more
```

```text
[1, 1, 2, 3, 1, 0, 1, 1]
```

Traced bits have no values: combine them with the functions of `lib.py`, not with `+`, `and` or
`if`. `model` computes each bit exactly, without normalization. `gemma.save` lowers it into the
layers of a real model and saves a checkpoint that `AutoModelForCausalLM` loads:

```python
from reifier import gemma  # needs huggingface_hub: uv run --with huggingface_hub python

repo = "unsloth/gemma-3-270m"  # or "google/gemma-4-E2B"
vocabulary = gemma.vocabulary(repo)  # {text of a token: its id in Gemma}
model = transformer(circuit, {vocabulary[str(token)]: code for token, code in codes.items()})
gemma.save(model, "out", repo, check_on=model.generate([vocabulary["1"]] * 2, 6))
```

| Read `src/reifier` in this order | |
|---|---|
| `circuit.py`, `layout.py`, `transformer.py` | the core: trace a circuit, give each bit a feature, make the weights |
| `lib.py`, `fold.py`, `check.py`, `show.py` | parts of circuits, folding of constants, checks, and printing |
| `lower_stream.py`, `lower.py` | lowering: the same computation with RMSNorm, GELU and RoPE |
| `checkpoint.py`, `gemma.py` | the tensors and checkpoint files of Gemma 3 and Gemma 4 |
| `beside.py`, `across.py`, `next_to.py` | a circuit in front of a pretrained model, across a text, next to its layers |
| `tiles.py`, `picture.py` | a layout in which each part of a circuit is a rectangle, and pictures of weights |

In `examples`, `adder.py` adds decimal numbers, `keccak.py` hashes tokens, and `alongside.py` puts
a hash and Gemma 3 270M in one model. `matrix.py` multiplies a matrix by a vector, both from the
tokens. `locker.py` holds a small network locked next to Gemma 3 270M: the model answers with it
after one seed token, the password, and sandbags after any other. `matrix_locker.py` locks the
matrix, and `chemistry.py` a trained classifier that tells whether some reagents yield a product.
`transforms.py` changes weights at random but keeps what the model computes, and `symmetry.py`
shows that a generic Gemma 3 allows no other such changes. `uniform.py` uses them to hide the
locker. `pictures.py` draws the MLP blocks of the chemistry locker next to Gemma in tiles, on the
left, and of the model of `uniform.py` for it, on the right, which computes the same: the first
block is at the bottom, and Gemma's features are on the right of each (see `picture.py`).
`matrices.py` saves their weights in `assets/matrices`, as matrices of 3-bit greys, a column per
feature: also with every weight of the chemistry locker, and of the model of `uniform.py` before
it changes it. `matrices_svg.py` draws each as an SVG file.

<p align="center">
  <img src="assets/chemistry.svg" width="384" alt="The chemistry locker in tiles next to Gemma 3 270M">
  <img src="assets/uniform.svg" width="384" alt="The same function, grey all over">
</p>

`uv run --with torch --with transformers --with huggingface_hub python -m pytest` also runs the
tests on a real Gemma. They need a GPU.
