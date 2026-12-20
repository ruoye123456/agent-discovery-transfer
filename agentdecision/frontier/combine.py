"""Group cross-fitting of the final readout only. No evaluation labels used."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from agentdecision.data.squares import blocks
from agentdecision.frontier.evaluation.report import ROOT, SPLITS, write


def fit(x):
    design = x.reshape(-1, x.shape[-1])
    target = np.tile([0, 1], len(x))
    lr = LogisticRegression().fit(design, target)
    return lr.coef_[0], float(lr.intercept_[0])


def main():
    sectors = json.loads((ROOT.parent / "curriculum/holdout.json").read_text())
    groups = [s for s, v in list(sectors.items())[:10] for _ in range(2 * len(v))]
    groups.extend(s for s, _, v in blocks("dev") for _ in v)
    unique = np.unique(groups)
    assert len(unique) == 10
    fold = np.searchsorted(unique, groups) % 5
    members = ["modern-clean", "small-clean", "large-clean"]
    score = {m: np.load(ROOT / "predictions" / f"{m}.npz") for m in members}
    table = []
    for size in [1, 2, 3]:
        names = members[:size]

        def stack(key, names=names):
            return np.stack([score[m][key] for m in names], axis=-1)

        x = stack("dev")
        pred = np.zeros(x.shape[:2])
        for i in range(5):
            w, b = fit(x[fold != i])
            pred[fold == i] = x[fold == i] @ w + b
        hit = (pred >= 0) == [0, 1]
        table.append(
            [
                size,
                hit.mean(),
                hit.all(1).mean(),
                0.5 * (hit.mean() + hit.all(1).mean()),
            ]
        )
        if size == 1:
            continue
        name = "duo" if size == 2 else "trio"
        w, b = fit(x)
        (ROOT / "artifacts" / f"{name}.json").write_text(
            json.dumps({"weights": dict(zip(names, w)), "bias": b}, indent=2) + "\n"
        )
        np.savez_compressed(
            ROOT / "predictions" / f"{name}.npz",
            threshold=0.0,
            dev=pred,
            **{k: stack(k) @ w + b for k in SPLITS},
        )
        for suffix in ("full", "control"):
            files = [ROOT / "predictions" / f"{m}-{suffix}.npy" for m in names]
            if all(f.exists() for f in files):
                z = np.stack([np.load(f) for f in files], axis=-1)
                np.save(ROOT / "predictions" / f"{name}-{suffix}.npy", z @ w + b)
    write("folds.csv", "members accuracy both quality", table)


if __name__ == "__main__":
    main()
