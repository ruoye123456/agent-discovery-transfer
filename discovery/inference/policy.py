"""NumPy policy used by evaluation and serving. No training dependencies."""

import numpy as np
from discovery.inference.engine import RUNS, coverage


def core(states):
    return np.bitwise_and.reduce(states[..., RUNS], axis=-1)


def scores(x, model):
    """Permutation-equivariant Deep Sets support logits."""

    def linear(z, name):
        return z @ model[name + ".weight"].T + model[name + ".bias"]

    a = (x - model["mu"]) / model["sd"]
    h = np.maximum(linear(a, "first"), 0)
    joined = np.concatenate([h, np.broadcast_to(h.mean(-2, keepdims=True), h.shape)], -1)
    v = np.maximum(linear(joined, "second"), 0)
    return linear(v, "last")[..., 0].clip(-12, 12)


def mass(logits, masks):
    """Unnormalized subset mass for support sets containing 2 to 4 documents."""
    n = logits.shape[-1]
    # At most four nonzero terms survive in a retrieved set.
    weights = coverage(masks, n) * np.exp(logits.astype("d"))[..., None, :]
    a, b, c, d = np.moveaxis(np.sort(weights, axis=-1)[..., -4:], -1, 0)
    return (
        a * b
        + a * c
        + a * d
        + b * c
        + b * d
        + c * d
        + a * b * c
        + a * b * d
        + a * c * d
        + b * c * d
        + a * b * c * d
    )


def choose(utility, clean):
    """Break ties by the clean objective, then the fixed catalog order."""
    keep = utility == utility.max(-1, keepdims=True)
    return np.where(keep, clean, -np.inf).argmax(-1)


def route(logits, states):
    robust = mass(logits, core(states))
    clean = mass(logits, states[..., RUNS[:, 0]])
    return choose(robust, clean)
