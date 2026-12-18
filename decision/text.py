"""Open vocabulary branch. No dependence on catalog IDs or reference tasks."""

import re

import numpy as np

from decision.features import tokens
from discovery.inference.encode import encode, init
from discovery.inference.router import RUNTIME


def clauses(task):
    parts = re.split(
        r"[?.!;]|\b(?:and|also|then|additionally)\b", task, flags=re.IGNORECASE
    )
    return [task] + [s.strip() for s in parts if len(s.strip()) >= 12][:6]


def describe(task, skills, vectors):
    a, b = vectors[: -len(skills)], vectors[-len(skills) :]
    sims = a @ b.T
    q = set(tokens(task))
    words = [set(tokens(t)) for t in skills]
    common = [s & q for s in words]
    lex = np.array(
        [
            [len(x), len(x) / max(len(s), 1), len(x) / max(len(q), 1)]
            for x, s in zip(common, words)
        ]
    )
    per = np.column_stack((sims[0], sims.max(0), sims.mean(0), lex))
    cover = sims.max(1)
    return np.concatenate(
        [
            [
                len(q),
                len(b),
                len(a),
                len(set.union(*common)) / max(1, len(q)),
                cover.min(),
                cover.mean(),
                cover.std(),
                (a[0] @ b.mean(0)) / max(0.00001, np.linalg.norm(b.mean(0))),
            ],
            per.min(0),
            per.mean(0),
            per.max(0),
            per.std(0),
        ]
    ).astype("f")


def features(task, skills):
    return describe(task, skills, encode(clauses(task) + skills))


def start():
    init(RUNTIME)


def batch(texts):
    return encode(texts)


if __name__ == "__main__":
    import multiprocessing as mp

    from decision.data import CACHE, load

    docs = load("docs")
    data = {k: load(k) for k in ["train", "dev", "test"]}
    texts = sorted(
        {
            s
            for rows in data.values()
            for r in rows
            for s in clauses(r["task"]) + [docs[t] for p in r["pair"] for t in p]
        }
    )
    print(len(texts), flush=True)
    with mp.get_context("fork").Pool(10, initializer=start) as pool:
        vectors = dict(
            zip(
                texts,
                np.concatenate(
                    pool.map(
                        batch,
                        [texts[i : i + 24] for i in range(0, len(texts), 24)],
                        chunksize=4,
                    )
                ),
            )
        )
    for name, rows in data.items():
        out = []
        for r in rows:
            q = r["task"]
            panels = [sorted(docs[t] for t in p) for p in r["pair"]]
            out.append(
                [
                    describe(q, p, np.stack([vectors[s] for s in clauses(q) + p]))
                    for p in panels
                ]
            )
        np.save(CACHE / (name + "-text.npy"), out)
        print(name, flush=True)
