"""Full-catalog toolkit retrieval. All learning and tuning precedes test scoring."""

import os
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize, MultiLabelBinarizer

ROOT = Path("Dataset")
SALT = os.environ.get("SPLIT_SALT", "")
OUT = Path("agentselect/results") / SALT
OUT.mkdir(exist_ok=True)


def rows(name):
    with (ROOT / (name + ".jsonl")).open() as f:
        yield from map(json.loads, f)


def first(s):
    s = re.split(r"\n\s*AI:", s[5:], maxsplit=1)[0]
    return " ".join(re.sub(r"\s*Begin!\s*$", "", s).lower().split())


def split(s):
    return int(hashlib.sha256((SALT + s).encode()).hexdigest(), 16) % 10


def data():
    tools = {x["name"]: x["description"] for x in rows("tools")}
    agents = list(rows("PartII/agents"))
    idx = {x["agent_id"]: i for i, x in enumerate(agents)}
    sets = [a["tools"] for a in agents]
    docs = [" ".join(t + " " + tools.get(t, "") for t in ts) for ts in sets]
    incidence = MultiLabelBinarizer(sparse_output=True).fit_transform(sets).astype("f")
    q = {x["query_id"]: first(x["query"]) for x in rows("PartII/queries")}
    labels = {r["query_id"]: idx[r["agent_ids"][0]] for r in rows("PartII/rankings")}
    ids = np.array(list(labels))
    texts = np.array([q[i] for i in ids], dtype=object)
    y = np.array(list(labels.values()))
    print(
        "records, groups, empty, missing tool names",
        len(y),
        len(set(texts)),
        sum(texts == ""),
        len(set().union(*sets) - tools.keys()),
    )
    assert len(idx) == len(docs) == 34230 and len(y) == 76139
    return docs, incidence, ids, texts, y, np.array([split(t) for t in texts])


def bm25(docs, queries):
    vec = CountVectorizer(dtype=np.float32)
    d = vec.fit_transform(docs)
    q = vec.transform(queries)
    df = np.bincount(d.indices, minlength=d.shape[1])
    length = d.sum(axis=1).A1
    k = 1.2 * (0.25 + 0.75 * length / length.mean())
    d.data *= 2.2 / (d.data + np.repeat(k, np.diff(d.indptr)))
    d.data *= np.log((len(docs) + 1) / (df[d.indices] + 0.5))
    return q, d.T.tocsr()


def transfer(b, power):
    degree = b.sum(axis=0).A1
    z = normalize(b.multiply(degree ** (-power / 2)))
    g = (z @ z.T).tocsr()
    g.setdiag(0)
    g.eliminate_zeros()
    return g


def scale(x):
    return x / np.maximum(x.max(axis=1, keepdims=True), 1e-12)


def rank(score, y):
    # Strictly better, then earlier catalog row for ties. No credit for zero evidence.
    v = score[np.arange(len(y)), y, None]
    r = 1 + (score > v).sum(1) + ((score == v) & (np.arange(score.shape[1]) < y[:, None])).sum(1)
    return np.where((v[:, 0] > 0) & (r <= 10), r, 11)


def main():
    docs, b, ids, texts, y, fold = data()
    tr = fold < 8
    print("split sizes", tr.sum(), (fold == 8).sum(), (fold == 9).sum())
    seen = np.bincount(y[tr], minlength=len(docs)) > 0
    covered = (b @ (b[seen].sum(axis=0).A1 > 0)) / b.sum(axis=1).A1
    v = TfidfVectorizer(sublinear_tf=True, dtype=np.float32)
    p = v.fit_transform(docs).T.tocsr()
    q = v.transform(texts)
    h = (
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, dtype=np.float32)
        .fit(texts[tr])
        .transform(texts)
    )
    ht = h[tr].T.tocsr()
    qb, db = bm25(docs, texts)
    graphs = [transfer(b, a) for a in (0, 1)]
    print("graph nnz", graphs[0].nnz)
    labels = y[tr]
    grid = [0, 0.125, 0.25, 0.5, 1, 2, 4]
    params = {}
    for split_id in (8, 9):
        ii = np.where(fold == split_id)[0]
        results = {}
        for start in range(0, len(ii), 128):
            if start % 1280 == 0:
                print(split_id, start)
            ix = ii[start : start + 128]

            def record(key, score):
                results.setdefault(key, []).append(rank(score, y[ix]))

            profile = scale((q[ix] @ p).toarray())
            lexical = scale((qb[ix] @ db).toarray())
            sim = (h[ix] @ ht).toarray()
            top = np.argpartition(-sim, 63, axis=1)[:, :64]
            val = np.take_along_axis(sim, top, axis=1)
            votes = sparse.csr_matrix(
                ((val**4).ravel(), (np.repeat(np.arange(len(ix)), 64), labels[top].ravel())),
                shape=profile.shape,
            )
            hist = scale(votes.toarray())
            record("TFIDF", profile)
            record("BM25", lexical)
            record("History", hist)
            base = (profile + lexical) / 2
            record("Profile", base)
            for name, signal in zip(
                ["Direct", "Overlap", "Discount"],
                [None] + [scale((votes @ g).toarray()) for g in graphs],
            ):
                pairs = (
                    [(a, 0) for a in grid]
                    if signal is None
                    else [(a, t) for a in grid for t in grid]
                )
                if split_id == 9:
                    pairs = [params[name]]
                for a, t in pairs:
                    score = base + a * hist
                    if t:
                        score += t * signal
                    record((name, a, t) if split_id == 8 else name, score)
                if signal is not None and split_id == 9:
                    record(name + "Only", signal)
                    record(name + "Fixed", base + params["Direct"][0] * hist + 0.5 * signal)
        r = {k: np.concatenate(v) for k, v in results.items()}
        if split_id == 8:
            hits = {k: int((v <= 10).sum()) for k, v in r.items()}
            for name in ["Direct", "Overlap", "Discount"]:
                params[name] = max((k for k in hits if k[0] == name), key=hits.get)[1:]
            (OUT / "validation.json").write_text(
                json.dumps(dict(params=params, hits={str(k): v for k, v in hits.items()}), indent=2)
            )
            print(params)
        else:
            np.savez_compressed(
                OUT / "ranks.npz",
                ids=ids[ii],
                seen=seen[y[ii]],
                coverage=covered[y[ii]],
                size=b.sum(axis=1).A1[y[ii]],
                **r,
            )
            for k, v in r.items():
                print(k, [(v[m] <= 10).mean() for m in [slice(None), seen[y[ii]], ~seen[y[ii]]]])


if __name__ == "__main__":
    main()
