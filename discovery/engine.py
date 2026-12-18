"""Eight deterministic retrieval modules and exact deletion sweeps."""

import re
from collections import Counter
from itertools import combinations
import numpy as np

TOOLS = ("bm25", "title", "phrase", "dense", "residual", "mention", "bridge", "expansion")
SETS = np.array(list(combinations(range(8), 4)))
WEIGHTS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.int16)
MASKS = (1 << SETS).sum(1)
RUNS = np.column_stack([MASKS, MASKS[:, None] ^ (1 << SETS)])
STOP = set(
    "a an the and or of in to is it that be are by on his her their as for with was at what where who how when which did do does were has have from this had".split()
)


def words(s):
    return re.findall(r"\w+", s.casefold())


def features(q, docs, z):
    n = len(docs)
    w = words(q)
    terms = sorted(set(w) - STOP) or [""]
    titles = [words(t) for t, _ in docs]
    texts = [words(t + " " + s) for t, s in docs]
    tf = np.array([[c[k] for k in terms] for c in map(Counter, texts)], dtype="f")
    lengths = np.array(list(map(len, texts)), dtype="f") + 1
    idf = np.log((n + 1) / ((tf > 0).sum(0) + 0.5))
    term_scores = 2.2 * tf * idf / (tf + 1.2 * (0.25 + 0.75 * lengths[:, None] / lengths.mean()))
    bm = term_scores.sum(1)
    title = np.array([len(set(terms) & set(t)) / max(1, len(set(t) - STOP)) for t in titles])
    pairs = set(zip(w, w[1:]))
    phr = np.array([len(pairs.intersection(zip(t, t[1:]))) for t in texts])
    dense = z[1:] @ z[0]
    names = [" " + " ".join(t) + " " for t in titles]
    norm = [" " + " ".join(t) + " " for t in texts]
    mentions = np.array([[name in t and len(name) > 3 for name in names] for t in norm], dtype="f")
    np.fill_diagonal(mentions, 0)
    sim = z[1:] @ z[1:].T
    np.fill_diagonal(sim, 0)
    title_terms = (set().union(*map(set, titles)) - STOP) - set(terms)
    nameset = [set(t) & title_terms for t in titles]
    body = [set(t) & title_terms for t in texts]
    link = np.array([[len(b & t) / max(1, len(t)) for t in nameset] for b in body], dtype="f")
    np.fill_diagonal(link, 0)
    static = np.stack([bm, title, phr, dense], 1).astype("f")
    rel = static / np.maximum(1e-6, static.max(0))
    hub = rel.mean(1)
    edge = np.stack([mentions, mentions.T, link, link.T, sim], -1)
    # Relational summaries from all candidate documents, without annotation features.
    summaries = np.concatenate([edge.max(0), edge.mean(0), (edge * hub[:, None, None]).max(0)], 1)
    f = np.column_stack(
        [
            static,
            rel,
            summaries,
            np.log(lengths),
            (tf > 0).mean(1),
            [t in " " + " ".join(w) + " " for t in names],
            np.full(n, len(w)),
            np.full(n, n),
        ]
    )
    return f.astype("f"), (static, term_scores.astype("f"), mentions, link, sim)


def module_scores(parts, selected):
    static, terms, mention, link, sim = parts
    unclaimed = (selected @ (terms > 0).astype("f")) == 0
    residual = unclaimed.astype("f") @ terms.T
    dynamic = np.stack(
        [residual, selected @ mention, selected @ link, selected @ sim + static[:, 3]], axis=1
    )
    scores = np.concatenate([np.broadcast_to(static.T, dynamic.shape), dynamic], axis=1)
    scores = np.round(scores, 5)
    scores = np.where(selected[:, None, :] > 0, -np.inf, scores)
    return scores


def execute(parts, masks=np.arange(1, 256)):
    """Retrieve four distinct documents for each mask, with state-dependent revoting."""
    n = len(parts[0])
    states = np.zeros(len(masks), dtype=np.int32)
    bits = 1 << np.arange(n, dtype=np.int32)
    path = np.empty((len(masks), 4), dtype=np.int16)
    for h in range(4):
        distinct, inv = np.unique(states, return_inverse=True)
        selected = ((distinct[:, None] & bits) > 0).astype("f")
        score = module_scores(parts, selected)
        top = np.argsort(-score, axis=2, kind="stable")[:, :, :3]
        votes = np.zeros(score.shape, dtype=np.int16)
        np.put_along_axis(
            votes, top, (np.take_along_axis(score, top, 2) > 0) * np.array([3, 2, 1]), 2
        )
        total = np.einsum("bi,bij->bj", WEIGHTS[masks], votes[inv])
        total[(states[:, None] & bits) > 0] = -1
        choice = total.argmax(1)
        path[:, h] = choice
        states |= bits[choice]
    return path, states


def coverage(states, n):
    return ((states[..., None] >> np.arange(n)) & 1).astype("f")
