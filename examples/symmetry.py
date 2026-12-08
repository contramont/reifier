"""Every continuous symmetry of a Gemma 3 with generic weights, counted.

A symmetry is a change of the weights that keeps every logit of every text. Those that a small
step can take form the null space of the Jacobian of all logits by all weights: a step along
any other direction changes some logit. This file computes that null space for small Gemma 3s
with random weights, in float64, on enough texts that the logits pin down every other
direction, and compares it with the span of the symmetries listed in `generators`. They
agree when the dimensions are equal and every generator is in the null space.

Run: uv run --with torch examples/symmetry.py [shape...] [eps]
The shapes are numbered 0 to 3, all by default. With eps, the norms add 1e-6 to the mean square.
"""

import math
import sys
from dataclasses import dataclass, replace

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)


@dataclass(frozen=True)
class Shape:
    features: int  # d
    tokens: int  # vocabulary
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int  # hidden units of an MLP
    eps: float = 0.0  # what RMSNorm adds to the mean square: 1e-6 in Gemma 3


def names(s: Shape) -> dict[str, tuple]:
    """The shape of every tensor, by name. A norm holds what it multiplies by: 1 + the stored
    weight in Gemma 3."""
    shapes = {"embed": (s.tokens, s.features), "final_norm": (s.features,)}
    for l in range(s.layers):
        shapes |= {
            f"{l}.in_norm": (s.features,),
            f"{l}.q": (s.heads * s.head_dim, s.features),
            f"{l}.k": (s.kv_heads * s.head_dim, s.features),
            f"{l}.v": (s.kv_heads * s.head_dim, s.features),
            f"{l}.q_norm": (s.head_dim,),
            f"{l}.k_norm": (s.head_dim,),
            f"{l}.o": (s.features, s.heads * s.head_dim),
            f"{l}.post_attn": (s.features,),
            f"{l}.pre_ff": (s.features,),
            f"{l}.gate": (s.hidden, s.features),
            f"{l}.up": (s.hidden, s.features),
            f"{l}.down": (s.features, s.hidden),
            f"{l}.post_ff": (s.features,),
        }
    return shapes


def random_weights(s: Shape, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    weights = {}
    for name, shape in names(s).items():
        if "norm" in name or name.endswith(("post_attn", "pre_ff", "post_ff")):
            weights[name] = 1 + 0.3 * torch.randn(shape, generator=g)
        else:
            fan_in = shape[1] if len(shape) == 2 and name != "embed" else s.features
            weights[name] = torch.randn(shape, generator=g) / math.sqrt(fan_in)
    return weights


def flat(weights: dict) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in weights.values()])


def unflat(vector: torch.Tensor, s: Shape) -> dict:
    out, at = {}, 0
    for name, shape in names(s).items():
        size = math.prod(shape)
        out[name] = vector[at : at + size].reshape(shape)
        at += size
    return out


def rms_norm(x, weight, eps):
    return weight * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)


def rope(x, positions):
    half = x.shape[-1] // 2
    angle = positions[:, None] * 10000.0 ** -(torch.arange(half) / half)
    first, second = x[..., :half], x[..., half:]
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.cat([first * cos - second * sin, second * cos + first * sin], -1)


def gelu(x):
    return x / 2 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def logits(w: dict, s: Shape, tokens: torch.Tensor) -> torch.Tensor:
    """The logits [text, position, token] of the Gemma 3 of weights `w`."""
    n, t = tokens.shape
    x = w["embed"][tokens] * math.sqrt(s.features)
    positions = torch.arange(t, dtype=torch.float64)
    causal = torch.ones(t, t, dtype=torch.bool).tril()
    for l in range(s.layers):
        z = rms_norm(x, w[f"{l}.in_norm"], s.eps)

        q, k, v = (
            (z @ w[f"{l}.{name}"].T).reshape(n, t, count, s.head_dim).transpose(1, 2)
            for name, count in (("q", s.heads), ("k", s.kv_heads), ("v", s.kv_heads))
        )
        q = rope(rms_norm(q, w[f"{l}.q_norm"], s.eps), positions)
        k = rope(rms_norm(k, w[f"{l}.k_norm"], s.eps), positions)
        k = k.repeat_interleave(s.heads // s.kv_heads, 1)
        v = v.repeat_interleave(s.heads // s.kv_heads, 1)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(s.head_dim)
        shares = torch.softmax(scores.masked_fill(~causal, -torch.inf), -1)
        attended = (shares @ v).transpose(1, 2).reshape(n, t, -1)
        x = x + rms_norm(attended @ w[f"{l}.o"].T, w[f"{l}.post_attn"], s.eps)
        z = rms_norm(x, w[f"{l}.pre_ff"], s.eps)
        hidden = gelu(z @ w[f"{l}.gate"].T) * (z @ w[f"{l}.up"].T)
        x = x + rms_norm(hidden @ w[f"{l}.down"].T, w[f"{l}.post_ff"], s.eps)
    return rms_norm(x, w["final_norm"], s.eps) @ w["embed"].T


def jacobian(w: dict, s: Shape, tokens, chunk: int = 64) -> torch.Tensor:
    """d logits / d weights: [logit, weight], by forward mode, `chunk` weights at a time."""
    point = flat(w)

    def f(v):
        return logits(unflat(v, s), s, tokens).reshape(-1)

    def column(tangent):
        return torch.func.jvp(f, (point,), (tangent,))[1]

    eye = torch.eye(len(point))
    columns = [torch.func.vmap(column)(eye[i : i + chunk]) for i in range(0, len(point), chunk)]
    return torch.cat(columns).T


def generators(w: dict, s: Shape) -> dict[str, list[dict]]:
    """The tangent of each symmetry, by family: a dict of weight changes. `exact` families keep
    the logits for any eps; the others only where eps is 0, as they change what a norm sees."""

    def zero():
        return {name: torch.zeros_like(t) for name, t in w.items()}

    families = {}

    def add(family, change):
        families.setdefault(family, []).append(change)

    hd, group = s.head_dim, s.heads // s.kv_heads
    for l in range(s.layers):
        # A pre-norm weight times c, the columns that read through it over c.
        for norm, readers in (("in_norm", "qkv"), ("pre_ff", ("gate", "up"))):
            for i in range(s.features):
                t = zero()
                t[f"{l}.{norm}"][i] = w[f"{l}.{norm}"][i]
                for r in readers:
                    t[f"{l}.{r}"][:, i] = -w[f"{l}.{r}"][:, i]
                add("pre-norm weight into readers [exact]", t)
        # The value of a hidden unit times c, its output weights over c.
        for j in range(s.hidden):
            t = zero()
            t[f"{l}.up"][j] = w[f"{l}.up"][j]
            t[f"{l}.down"][:, j] = -w[f"{l}.down"][:, j]
            add("MLP value scale [exact]", t)
        # Any invertible map B of the values of a key-value head, and B^-1 into o_proj.
        for kv in range(s.kv_heads):
            for a in range(hd):
                for b in range(hd):
                    t = zero()
                    t[f"{l}.v"][kv * hd + a] = w[f"{l}.v"][kv * hd + b]
                    for h in range(kv * group, (kv + 1) * group):
                        t[f"{l}.o"][:, h * hd + b] = -w[f"{l}.o"][:, h * hd + a]
                    add("attention values GL(head_dim) [exact]", t)
        # A pair of RoPE dimensions: the query norm times c on it, the key norm over c.
        for pair in range(hd // 2):
            t = zero()
            for dim in (pair, pair + hd // 2):
                t[f"{l}.q_norm"][dim] = w[f"{l}.q_norm"][dim]
                t[f"{l}.k_norm"][dim] = -w[f"{l}.k_norm"][dim]
            add("query/key norm per RoPE pair [exact]", t)
        # Each query head, and each key head, times c > 0: the query and key norms divide it out.
        for name, count in (("q", s.heads), ("k", s.kv_heads)):
            for h in range(count):
                t = zero()
                t[f"{l}.{name}"][h * hd : (h + 1) * hd] = w[f"{l}.{name}"][h * hd : (h + 1) * hd]
                add("query or key head scale [up to eps]", t)
        # o_proj or down_proj times c: the post-norm divides it out.
        for name in ("o", "down"):
            t = zero()
            t[f"{l}.{name}"] = w[f"{l}.{name}"].clone()
            add("o_proj or down_proj scale [up to eps]", t)
    # The whole stream times c: the embedding and every post-norm times c, the final norm over c.
    t = zero()
    t["embed"] = w["embed"].clone()
    for l in range(s.layers):
        for name in ("post_attn", "post_ff"):
            t[f"{l}.{name}"] = w[f"{l}.{name}"].clone()
    t["final_norm"] = -w["final_norm"]
    add("stream scale [up to eps]", t)
    return families


def principal_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The cosines of the principal angles between the column spans of a and b."""
    qa, _ = torch.linalg.qr(a)
    qb, _ = torch.linalg.qr(b)
    return torch.linalg.svdvals(qa.T @ qb)


def study(s: Shape, texts: int = 150, length: int = 6, seed: int = 0):
    w = random_weights(s, seed)
    g = torch.Generator().manual_seed(seed + 1)
    tokens = torch.randint(0, s.tokens, (texts, length), generator=g)
    j = jacobian(w, s, tokens)
    scale = j.norm(dim=0).clamp_min(1e-300)  # columns of 1: the rank does not change
    params = j.shape[1]
    families = generators(w, s)
    tangents = torch.stack([flat(t) for ts in families.values() for t in ts], 1)
    # The null space: right singular vectors of the smallest singular values.
    _, sigma, vh = torch.linalg.svd(j / scale, full_matrices=False)
    sigma = torch.cat([sigma, torch.zeros(params - len(sigma))])
    return s, sigma, vh, scale, j, families, tangents


def report(s: Shape, **kw):
    s, sigma, vh, scale, j, families, tangents = study(s, **kw)
    params = j.shape[1]
    top = sigma[0]
    print(f"\n{s}\n  weights {params}, logits {j.shape[0]}")
    for name, ts in families.items():
        t = torch.stack([flat(x) for x in ts], 1)
        moved = (j @ t).norm(dim=0) / (j.norm() * t.norm(dim=0) / math.sqrt(params))
        print(f"  {len(ts):5d}  {name:45s} logit change per unit step {moved.max():.1e}")
    rank_g = torch.linalg.matrix_rank(tangents * scale[:, None]).item()
    print(f"  generators: {tangents.shape[1]}, independent: {rank_g}")
    for tol in (1e-12, 1e-9, 1e-4):
        null = int((sigma < tol * top).sum())
        print(f"  null space (singular values under {tol:g} of the largest): {null}")
    # Singular values around the gap.
    order = sigma.sort().values
    n_exact = int((sigma < 1e-9 * top).sum())
    print("  smallest singular values / largest:", end=" ")
    print(" ".join(f"{v / top:.0e}" for v in order[max(0, n_exact - 3) : n_exact + 4]))
    # Does the null space equal the span of the generators (in scaled coordinates)?
    null_basis = vh[sigma < 1e-9 * top].T  # [weight, null]
    gen = tangents * scale[:, None]  # tangents in the coordinates where columns of J are 1
    cos = principal_cos(null_basis, gen)
    print(f"  null space vs generators: {len(cos)} principal cosines, smallest {cos.min():.12f}")
    return n_exact, rank_g


if __name__ == "__main__":
    shapes = [
        Shape(features=8, tokens=16, layers=2, heads=2, kv_heads=1, head_dim=4, hidden=16),
        Shape(features=12, tokens=20, layers=2, heads=4, kv_heads=2, head_dim=4, hidden=12),
        Shape(features=8, tokens=16, layers=3, heads=4, kv_heads=1, head_dim=4, hidden=10),
        Shape(features=10, tokens=16, layers=2, heads=2, kv_heads=2, head_dim=6, hidden=8),
    ]
    which = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(len(shapes))
    eps = 1e-6 if "eps" in sys.argv else 0.0
    for i in which:
        report(replace(shapes[i], eps=eps))
