"""Local tool attribution from a query-conditioned neighborhood."""

from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from agentselect.retrieval.experiment import bm25, data, scale, transfer, SALT

CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)


def take(a, index):
    return np.take_along_axis(a, index, axis=1)


def tool_summary(evidence, membership, candidates):
    """Unpadded reductions handle profiles with hundreds of tools."""
    rows = membership[candidates.ravel()]
    counts = np.diff(rows.indptr)
    values = evidence[
        np.repeat(np.arange(len(candidates)), counts.reshape(candidates.shape).sum(1)), rows.indices
    ]
    lo, hi, total = [
        op.reduceat(values, rows.indptr[:-1]).reshape(candidates.shape)
        for op in [np.minimum, np.maximum, np.add]
    ]
    return [lo, hi, total, total / counts.reshape(candidates.shape)]


def decompose(z, neighbors, similarity):
    """Solve one K by K dual problem per query, without forming a dense catalog kernel."""
    n, k = neighbors.shape
    local = z[neighbors.ravel()]
    # Put each query in a separate block of the tool space.
    block = sparse.csr_matrix(
        (
            local.data,
            local.indices + np.repeat(np.arange(n) * z.shape[1], np.diff(local.indptr[::k])),
            local.indptr,
        ),
        shape=(n * k, n * z.shape[1]),
    )
    gram = (block @ block.T).tocoo()
    A = np.zeros((n, k, k), dtype="f")
    A[gram.row // k, gram.row % k, gram.col % k] = gram.data
    A[:, np.arange(k), np.arange(k)] += 0.25
    dual = np.linalg.solve(A, similarity[..., None]).reshape(-1)
    return [(block.T @ w).reshape(n, -1) for w in [similarity.ravel(), dual]]


def generate(docs, b, history, labels, queries):
    v = TfidfVectorizer(dtype=np.float32, sublinear_tf=True)
    p = v.fit_transform(docs).T.tocsr()
    q = v.transform(queries)
    h = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    ht = h.fit_transform(history).T.tocsr()
    qh = h.transform(queries)
    qb, db = bm25(docs, queries)
    graph = transfer(b, 0)
    z = normalize(b)
    freq = np.bincount(labels, minlength=len(docs))
    sizes = b.sum(1).A1
    out = []
    for start in range(0, len(queries), 128):
        if start % 2560 == 0:
            print("feature batch", start, len(queries))
        sl = slice(start, start + 128)
        text = (q[sl] @ p).toarray()
        bm = (qb[sl] @ db).toarray()
        s = (qh[sl] @ ht).toarray()
        nn = np.argpartition(-s, 63, axis=1)[:, :64]
        sim, ids = take(s, nn), labels[nn]
        votes = sparse.csr_matrix(
            ((sim**4).ravel(), (np.repeat(np.arange(len(s)), 64), ids.ravel())), shape=text.shape
        )
        hist, cross = votes.toarray(), (votes @ graph).toarray()
        profile = (scale(text) + scale(bm)) * 0.5
        plain = profile + scale(hist) + 0.5 * scale(cross)
        pool = np.maximum(scale(profile), scale(plain))
        k = min(64, len(docs))
        cand = np.argpartition(-pool, k - 1, axis=1)[:, :k]
        base = [take(a, cand) for a in (text, bm, profile, hist, cross, plain)]
        base += [freq[cand], sizes[cand]]
        for a in [text, bm, hist, cross, sim]:
            base.append(np.broadcast_to(a.max(1, keepdims=True), cand.shape))
        for evidence in decompose(z, ids, sim):
            base.extend(tool_summary(evidence, b, cand))
        out.append((cand, np.stack(base, axis=-1).astype("f")))
    return [np.concatenate(parts) for parts in zip(*out)]


def source():
    docs, b, ids, texts, y, f = data()
    tr = f < 8
    ev = ~tr
    cand, x = generate(docs, b, texts[tr], y[tr], texts[ev])
    np.savez(
        CACHE / (SALT + "source.npz"),
        cand=cand,
        x=x,
        y=y[ev],
        ids=ids[ev],
        f=f[ev],
        seen=np.isin(y[ev], y[tr]),
    )


if __name__ == "__main__":
    source()
