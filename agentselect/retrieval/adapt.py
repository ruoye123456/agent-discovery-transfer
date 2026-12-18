"""Estimate a batch prior from the history membership of text winners."""

from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from agentselect.retrieval.learn import MODELS, predict, rank
from agentselect.retrieval.local import CACHE
from agentselect.analysis.analyze import metrics
import csv


def anchor(x):
    return x[np.arange(len(x)), x[:, :, 2].argmax(1), 6] > 0


def correct(score, x, pi, fallback=False):
    seen = x[:, :, 6] > 0
    # A boundary estimate requests a lexically ordered partition.
    if fallback:
        return x[:, :, 2] + 2 * (seen == (pi >= 1))
    return score + logit(np.clip(pi, 0.01, 0.99)) * seen


def run(tag, writer, stress):
    d = dict(np.load(CACHE / (tag + ".npz")))
    val = d["f"] == 8
    x = d["x"][val]
    hit = d["cand"][val] == d["y"][val, None]
    a = anchor(x)
    p = d["seen"][val]
    prior = p.mean()
    low, high = a[~p].mean(), a[p].mean()

    def estimate(z):
        return np.clip((z.mean() - low) / (high - low), 0, 1)

    def outside(z):
        def radius(n):
            return np.sqrt(np.log(120) / (2 * n))

        return z.mean() + radius(len(z)) < low - radius((~p).sum()) or z.mean() - radius(
            len(z)
        ) > high + radius(p.sum())

    tests = {tag: {k: v[~val] for k, v in d.items()}}
    if tag == "source":
        tests["mule"] = dict(np.load(CACHE / "mule.npz"))
    output = {k: dict(np.load("agentselect/results/" + k + ".npz")) for k in tests}
    for method in ["Pooled", "Ridge"]:
        cols = MODELS[method]
        model = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=15,
            learning_rate=0.1,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=1220,
        )
        model.fit(x[:, :, cols].reshape(-1, len(cols)), hit.ravel())
        for key, t in tests.items():
            tx = t["x"]
            raw = predict(model, tx, cols)
            np.testing.assert_array_equal(rank(t, raw), output[key][method])
            evidence = anchor(tx)
            # Never pool a paraphrase with its original to infer the prior.
            batch = t.get("edited", np.zeros(len(tx), bool))
            corrected = raw.copy()
            odds = raw.copy()
            for flag in np.unique(batch):
                m = batch == flag
                pi = estimate(evidence[m])
                centered = raw[m] - logit(prior) * (tx[m, :, 6] > 0)
                odds[m] = correct(centered, tx[m], pi)
                corrected[m] = correct(centered, tx[m], pi, outside(evidence[m]))
                if method == "Ridge":
                    writer.writerow(
                        [key, int(flag), *np.round([prior, low, high, evidence[m].mean(), pi], 5)]
                    )
            if method == "Ridge":
                output[key]["Odds"] = rank(t, odds)
            r = rank(t, corrected)
            output[key]["Adapt" + method] = r
            print(key, method, metrics(r).round(2))
            if key in ["source", "replicationsource"] and method == "Ridge":
                rng = np.random.default_rng(1220)
                for warm in [0, 250, 500, 750, 1000]:
                    for seed in range(30):
                        ix = np.concatenate(
                            [
                                rng.choice(np.flatnonzero(t["seen"] == v), n, replace=False)
                                for v, n in [(True, warm), (False, 1000 - warm)]
                            ]
                        )
                        pi = estimate(evidence[ix])
                        sub = {k: t[k][ix] for k in ["cand", "y"]}
                        centered = raw[ix] - logit(prior) * (tx[ix, :, 6] > 0)
                        shifted = correct(centered, tx[ix], pi, outside(evidence[ix]))
                        naive = rank(sub, correct(centered, tx[ix], pi, pi == 0 or pi == 1))
                        after = rank(sub, shifted)
                        before = output[key][method][ix]
                        stress.writerow(
                            [
                                key,
                                warm,
                                seed,
                                pi,
                                *metrics(before),
                                *metrics(after),
                                *metrics(naive),
                            ]
                        )
    for key, out in output.items():
        np.savez_compressed(Path("agentselect/results") / (key + ".npz"), **out)


if __name__ == "__main__":
    with (
        threadpool_limits(limits=4),
        open("agentselect/results/priors.csv", "w") as f,
        open("agentselect/results/stress.csv", "w") as g,
    ):
        w, s = [csv.writer(stream, lineterminator="\n") for stream in (f, g)]
        w.writerow(["dataset", "edited", "prior", "low", "high", "observed", "estimate"])
        s.writerow(
            [
                "dataset",
                "warm",
                "seed",
                "estimate",
                "H1",
                "H10",
                "MRR",
                "adapt1",
                "adapt10",
                "adaptMRR",
                "naive1",
                "naive10",
                "naiveMRR",
            ]
        )
        for tag in ["source", "replicationsource", "blocked", "confirmblocked"]:
            if Path("agentselect/results", tag + ".npz").exists():
                run(tag, w, s)
