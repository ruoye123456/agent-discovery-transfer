"""Sparse task memory plus permutation-invariant evidence for missing skills."""

import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL = Path(__file__).parent / "model"


def tokens(s):
    return re.findall("[a-z0-9]+", re.sub("([a-z])([A-Z])", r"\1 \2", s).lower())


def build():
    from decision.data import load

    rows = load("ref")
    docs = load("docs")
    names = sorted(set(docs.values()))
    ids = {v: i + 1 for i, v in enumerate(names)}
    skills = np.zeros((len(rows), 6), dtype=np.int32)
    for i, r in enumerate(rows):
        skills[i, : len(r["gold"])] = [ids[docs[t]] for t in r["gold"]]
    v = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.18, dtype=np.float32, binary=True
    )
    x = v.fit_transform(r["task"] for r in rows).T.tocsr()
    sparse.save_npz(MODEL / "index.npz", x)
    np.savez_compressed(
        MODEL / "catalog.npz",
        skills=skills,
        idf=v.idf_,
        names=np.array(names),
        terms=v.get_feature_names_out().astype(str),
    )
    print(x.shape, x.nnz, flush=True)


class Index:
    def __init__(self):
        spec = np.load(MODEL / "catalog.npz")
        self.ids = {s: i + 1 for i, s in enumerate(spec["names"].tolist())}
        self.skills = spec["skills"]
        self.freq = np.bincount(self.skills.ravel(), minlength=len(self.ids) + 2)
        v = TfidfVectorizer(
            ngram_range=(1, 2),
            binary=True,
            dtype=np.float32,
            vocabulary=spec["terms"].tolist(),
        )
        v.idf_ = spec["idf"]
        self.v = v
        self.x = sparse.load_npz(MODEL / "index.npz")
        # Sparse counts of reference requests containing both a term and a skill.
        links = sparse.csr_matrix(
            (
                np.ones(self.skills.size, dtype="f"),
                (np.repeat(np.arange(len(self.skills)), 6), self.skills.ravel()),
            ),
            shape=(len(self.skills), len(self.freq)),
        )
        binary = self.x.copy()
        binary.data.fill(1)
        self.co = (binary @ links).tocsr()
        self.co.sort_indices()
        self.df = np.diff(self.x.indptr)
        self.idf = {
            s: v.idf_[i] for i, s in enumerate(spec["terms"].tolist()) if " " not in s
        }

    def retrieve(self, task):
        q = self.v.transform([task])
        sim = (q @ self.x).toarray()[0]
        ix = np.argpartition(-sim, 127)[:128]
        ix = ix[np.argsort(-sim[ix])]
        sims = sim[ix]
        panels = self.skills[ix]
        unique, inverse = np.unique(panels, return_inverse=True)
        membership = np.zeros((128, len(unique)), dtype="f")
        membership[np.arange(128)[:, None], inverse.reshape(128, -1)] = 1
        membership[:, 0] = 0
        z = membership / np.maximum(1, membership.sum(1, keepdims=True)) ** 0.5
        a = z[:48]
        gram = a @ a.T
        gram.flat[::49] += 0.25
        ridge = a.T @ np.linalg.solve(gram, sims[:48])
        weights = np.stack(
            [
                ridge,
                sims @ z,
                (sims**4) @ z,
                (sims[:10] @ z[:10]),
                (sims[:, None] * membership).max(0),
            ],
            1,
        )
        # Each task term supplies evidence for skills it predicts beyond chance.
        terms = q.indices
        count = self.co[terms].tocoo()
        keep = count.col != 0
        i, j, n = count.row[keep], count.col[keep], count.data[keep]
        df = self.df[terms][i]
        lift = np.maximum(
            0, np.log((n + 0.1) * len(self.skills) / ((df + 1) * (self.freq[j] + 1)))
        )
        evidence = lift * n / (n + 2)
        affinity = np.bincount(j, evidence, minlength=len(self.freq))
        strength = evidence * n / (df + 1)
        peaks = np.zeros(len(terms) + 1)
        np.maximum.at(peaks, i, strength)
        return (
            set(tokens(task)),
            sims,
            panels,
            unique,
            weights,
            (affinity, peaks, i, j, strength),
        )

    def features(self, context, skills):
        task, sims, panels, unique, w, signal = context
        affinity, peaks, i, j, strength = signal
        skills = sorted(set(skills))
        ids = np.array([self.ids.get(t, len(self.ids) + 1) for t in skills])
        selected = (j[:, None] == ids).any(1)
        explained = np.zeros_like(peaks)
        np.maximum.at(explained, i[selected], strength[selected])
        residual = peaks - explained
        competition = affinity.copy()
        competition[ids] = 0
        missing = np.sort(np.partition(competition, -4)[-4:])[::-1]
        coverage = [
            *missing,
            affinity[ids].min() - missing[0],
            affinity[ids].sum() - missing.sum(),
            explained.sum(),
            explained.max(),
            residual.sum(),
            residual.max(),
            residual.sum() / (peaks.sum() + 1e-5),
            np.sum(residual > 1),
            np.sum(residual > 2),
        ]
        counts = (panels != 0).sum(1)
        inside = (panels[:, :, None] == ids).any(2).sum(1)
        shared = inside / np.maximum(1, counts)
        hit = unique[:, None] == ids
        own = hit.T @ w
        outside = w[~hit.any(1)]
        best = np.sort(outside, axis=0)[-4:][::-1]
        wordsets = [set(tokens(t)) for t in skills]
        overlap = [task & s for s in wordsets]

        def mass(s):
            return sum(float(self.idf.get(t, 4)) ** 2 for t in sorted(s))

        union = set.union(*overlap)
        lex = np.array(
            [
                [
                    len(o),
                    mass(o),
                    mass(o) / (1 + mass(s)),
                    mass(o) / (1 + mass(task)),
                    max((self.idf.get(t, 4) for t in o), default=0),
                ]
                for s, o in zip(wordsets, overlap)
            ]
        )
        per = np.column_stack([own, lex, affinity[ids], np.log1p(self.freq[ids])])
        base = [
            len(ids),
            len(task),
            mass(union) / (1 + mass(task)),
            *sims[[0, 4, 31, 127]],
        ]
        for mask in (
            shared == 1,
            inside == len(ids),
            (shared == 1) & (inside == len(ids)),
            inside > 0,
        ):
            base.extend([(mask * sims).max(), mask.sum(), (mask * sims**3).sum()])
        base.extend(
            [
                (shared * sims).max(),
                (shared @ sims) / (1e-7 + sims.sum()),
                shared[0],
                inside[0],
            ]
        )
        return np.concatenate(
            [
                base,
                coverage,
                per.min(0),
                per.max(0),
                per.mean(0),
                per.sum(0),
                np.sort(per, axis=0)[max(0, len(ids) - 2)],
                best.ravel(),
                own.sum(0) - best[0],
                own.max(0) - best[0],
            ]
        ).astype("f")


def extract(r):
    c = idx.retrieve(r["task"])
    return [idx.features(c, [docs[t] for t in p]) for p in r["pair"]]


if __name__ == "__main__":
    import multiprocessing as mp

    from decision.data import CACHE, load

    build()
    idx = Index()
    docs = load("docs")
    with mp.get_context("fork").Pool(8) as pool:
        for split in ("train", "dev", "test"):
            a = np.array(pool.map(extract, load(split), chunksize=48))
            print(split, a.shape, flush=True)
            np.save(CACHE / (split + ".npy"), a)
