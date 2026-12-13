"""The logits of a model on many texts at once, to check that a changed model computes what it
did: the answers of the locker of locker.py after its texts, and the top tokens of its
pretrained model on a text. `all_logits` gives what gemma.run gives, but on all the texts at
once: it reads each tensor once, not once a text, computes the stream of a beginning that texts
share once, and leaves out the hidden units and features of an MLP that add 0.
"""

import math

import locker
import numpy as np

from reifier import checkpoint, gemma, next_to

SEEDS = 4  # the seed tokens that the locker is checked on: the password and 3 others
INPUTS = range(1000, 1032)  # the input tokens: the lowest 5 bits of their ids take every value
TEXT = 128  # the tokens of the text on which the pretrained model is compared, after <bos>
LEAD = 1.0  # its top token counts where it leads the next by this many logits, as in matrix.py


def pretrained_text(lock: locker.Locker, length: int = TEXT) -> list[int]:
    """The first `length` tokens of a text for the pretrained model of `lock`: the words of
    next_to.py's docstring."""
    return next_to.words(gemma.vocabulary(lock.repo), next_to.__doc__)[:length]


def locker_texts(lock: locker.Locker) -> list[list[int]]:
    """<bos>, a seed token and an input token: the password and other seed tokens, with each of
    INPUTS."""
    seeds = [lock.password, *range(lock.password + 1, lock.password + SEEDS)]
    return [[locker.BOS, seed, token] for seed in seeds for token in INPUTS]


def prefixes(texts: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Each different beginning of `texts`, texts of one length, once: the last token of each,
    and at[text, position], the beginning that ends there. Texts that begin alike have the same
    stream there, as a token attends only to the tokens before it."""
    found = {}
    at = [
        [found.setdefault(tuple(text[: p + 1]), len(found)) for p in range(len(text))]
        for text in texts
    ]
    return np.array([beginning[-1] for beginning in found]), np.array(at)


def attention(weights, config: dict, layer: int, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """gemma.run_attention for several texts of one length: x [row, feature] is the stream at
    the end of each beginning of `prefixes`, and at[text, position] says which is where."""
    texts, positions = at.shape
    name = f"layers.{layer}."
    offset = gemma.norm_offset(config)
    head_dim = len(weights[name + "self_attn.q_norm.weight"])
    frequencies = gemma.rope_frequencies(config, config["layer_types"][layer], head_dim // 2)
    z = gemma.rms_norm(x, offset + weights[name + "input_layernorm.weight"])

    def heads(projection: str) -> np.ndarray:  # [text, head, position, dimension]
        projected = gemma.project(z, weights[name + f"self_attn.{projection}_proj.weight"])[at]
        return projected.reshape(texts, positions, -1, head_dim).transpose(0, 2, 1, 3)

    queries = gemma.rms_norm(heads("q"), offset + weights[name + "self_attn.q_norm.weight"])
    keys = gemma.rms_norm(heads("k"), offset + weights[name + "self_attn.k_norm.weight"])
    values = heads("v")
    if config["model_type"] == "gemma4_text":
        values = gemma.rms_norm(values, 1.0)
    per_key = queries.shape[1] // keys.shape[1]  # the heads that share each key and each value
    queries = queries.reshape(-1, positions, head_dim)  # [text * head, position, dimension]
    keys = np.repeat(keys, per_key, axis=1).reshape(queries.shape)
    values = np.repeat(values, per_key, axis=1).reshape(queries.shape)
    scores = gemma.rope(queries, frequencies) @ gemma.rope(keys, frequencies).swapaxes(1, 2)
    scores = scores * config.get("query_pre_attn_scalar", 1) ** -0.5
    back = np.arange(positions)[:, None] - np.arange(positions)
    window = config["sliding_window"] if "sliding" in config["layer_types"][layer] else positions
    scores = np.where((back >= 0) & (back < window), scores, -np.inf)
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    shares = shares / shares.sum(axis=-1, keepdims=True)
    attended = (shares @ values).reshape(texts, -1, positions, head_dim).transpose(0, 2, 1, 3)
    _, first = np.unique(at, return_index=True)  # where each beginning ends first
    joined = attended.reshape(texts * positions, -1)[first]
    written = gemma.project(joined, weights[name + "self_attn.o_proj.weight"])
    return gemma.rms_norm(written, offset + weights[name + "post_attention_layernorm.weight"])


def gelu(x: np.ndarray) -> np.ndarray:
    """Gemma's GELU, with the tanh of gemma.mlp_output."""
    return x / 2 * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def compact(weights, config: dict) -> dict[int, tuple]:
    """Each MLP block without its zeros, by the number of its layer: (w_gate, w_value, w_out,
    reads, writes). It keeps the hidden units that have weights, and of those, the features that
    they read, `reads`, and those that they write, `writes`. All else adds 0."""
    blocks = {}
    for layer in range(len(config["layer_types"])):
        name = f"layers.{layer}."
        if name + "mlp.gate_proj.weight" in weights:
            parts = [weights[name + f"mlp.{part}_proj.weight"] for part in ("gate", "up", "down")]
            units = parts[0].any(axis=1) & parts[1].any(axis=1) & parts[2].any(axis=0)
            # np.take, as indexing columns, [:, units], is slower by 50 times
            w_gate, w_value = parts[0][units], parts[1][units]
            w_out = np.compress(units, parts[2], axis=1)
            reads = np.flatnonzero(w_gate.any(axis=0) | w_value.any(axis=0))
            writes = np.flatnonzero(w_out.any(axis=1))
            w_gate, w_value = (np.take(w, reads, axis=1) for w in (w_gate, w_value))
            blocks[layer] = (w_gate, w_value, w_out[writes], reads, writes)
    return blocks


def block(weights, config: dict, layer: int, x: np.ndarray, compacted: tuple) -> np.ndarray:
    """gemma.run_block, with the block `compacted` as `compact` gives it."""
    w_gate, w_value, w_out, reads, writes = compacted
    name = f"layers.{layer}."
    offset = gemma.norm_offset(config)
    z = gemma.rms_norm(x, offset + weights[name + "pre_feedforward_layernorm.weight"])
    z = np.take(z, reads, axis=1)
    hidden = gelu(gemma.project(z, w_gate)) * gemma.project(z, w_value)
    output = np.zeros_like(x)
    output[:, writes] = gemma.project(hidden, w_out)
    return gemma.rms_norm(output, offset + weights[name + "post_feedforward_layernorm.weight"])


def last_streams(weights, config: dict, texts: list[list[int]], blocks: dict) -> np.ndarray:
    """The stream [text, position, feature] after the last layer, for texts of one length:
    gemma.run on all of them at once, with the MLP blocks of `compact`. Each tensor is read once,
    not once a text, and the stream of a beginning that texts share is computed once."""
    tokens, at = prefixes(texts)
    x = weights["embed_tokens.weight"][tokens] * math.sqrt(config["hidden_size"])
    for layer in range(len(config["layer_types"])):
        name = f"layers.{layer}."
        if name + "self_attn.q_proj.weight" in weights:
            x = x + attention(weights, config, layer, x, at)
        if layer in blocks:
            x = x + block(weights, config, layer, x, blocks[layer])
        if name + "layer_scalar" in weights:
            x = x * weights[name + "layer_scalar"]
    return x[at]


def all_logits(weights, config: dict, texts: list[list[int]], text: list[int]) -> np.ndarray:
    """The logits [position, token] at the end of each of `texts`, then at each position of
    <bos> and `text`, but the third: there the locker answers."""
    blocks = compact(weights, config)
    ends = last_streams(weights, config, texts, blocks)[:, -1]
    stream = last_streams(weights, config, [[locker.BOS, *text]], blocks)[0]
    return gemma.logits(weights, config, np.vstack([ends, np.delete(stream, 2, axis=0)]))


def rounded(weights):
    """`weights` with each tensor rounded to bf16, as a checkpoint holds it: in place, a chunk
    at a time, as checkpoint.write does, so that it needs no copy of a whole tensor."""
    for name, tensor in weights.items():
        weights[name] = tensor = np.ascontiguousarray(tensor)
        flat = tensor.reshape(-1)  # a view, as the tensor is contiguous
        for start in range(0, len(flat), checkpoint.CHUNK):
            chunk = flat[start : start + checkpoint.CHUNK]
            if chunk.any():
                chunk[:] = checkpoint.round_to_bf16(chunk)
    return weights


def compare(logits: np.ndarray, before: np.ndarray, answers: list[int]) -> tuple[float, float]:
    """The share of `answers` that `logits` give at the ends of the texts, and at the other
    positions, where the top token of `before` leads the next by LEAD or more, the share of those
    where `logits` give it too."""
    count = len(answers)
    top = logits.argmax(axis=1)
    second, first = np.partition(before[count:], -2, axis=1)[:, -2:].T
    clear = first - second >= LEAD
    same = top[count:] == before[count:].argmax(axis=1)
    return np.mean(top[:count] == answers), np.mean(same[clear])
