"""Train matched rerankers on calibration requests and save held-out rankings."""

from pathlib import Path
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from agentselect.retrieval.local import CACHE
from agentselect.analysis.analyze import metrics

BASE = list(range(13))
MODELS = dict(
    Pooled=BASE,
    Marginal=BASE + list(range(13, 17)),
    Ridge=BASE + list(range(17, 21)),
    Joint=list(range(21)),
)


def rank(data, s):
    c = data["cand"]
    ix = c == data["y"][:, None]
    gold = np.where(ix, s, -np.inf).max(1, keepdims=True)
    return np.where(
        ix.any(1), 1 + ((s > gold) | ((s == gold) & (c < data["y"][:, None]))).sum(1), 65
    )


def predict(model, x, cols):
    return model.decision_function(x[:, :, cols].reshape(-1, len(cols))).reshape(x.shape[:2])


def run(tag):
    d = dict(np.load(CACHE / (tag + ".npz")))
    val = d["f"] == 8
    test = {k: v[~val] for k, v in d.items()}
    sets = {tag: test}
    if tag == "source":
        sets["mule"] = dict(np.load(CACHE / "mule.npz"))
    output = {}
    for key, ds in sets.items():
        out = {k: v for k, v in ds.items() if k in ("ids", "y", "seen", "edited")}
        out["PoolHit"] = (ds["cand"] == ds["y"][:, None]).any(1)
        for j, name in [(2, "TextPool"), (5, "PlainPool")]:
            out[name] = rank(ds, ds["x"][:, :, j])
        output[key] = out
    y = (d["cand"][val] == d["y"][val, None]).ravel()
    x = d["x"][val].reshape(len(y), -1)
    for name, cols in MODELS.items():
        start = time.monotonic()
        model = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=15,
            learning_rate=0.1,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=1220,
        )
        model.fit(x[:, cols], y)
        for key, ds in sets.items():
            r = rank(ds, predict(model, ds["x"], cols))
            output[key][name] = r
            print(tag, key, name, metrics(r).round(2), round(time.monotonic() - start, 1))
    for key, out in output.items():
        np.savez_compressed(Path("agentselect/results") / (key + ".npz"), **out)


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=4):
        for name in sys.argv[1:] or ["source", "replicationsource", "blocked", "confirmblocked"]:
            run(name)
