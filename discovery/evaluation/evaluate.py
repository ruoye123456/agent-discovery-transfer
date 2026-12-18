"""Frozen routing evaluation. Select the release from validation rows only."""

import csv
import hashlib
import json
import shutil
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from discovery.experiments.data import TASKS, CACHE, ROOT, OUT
from discovery.inference.engine import RUNS, MASKS, coverage
from discovery.inference.policy import core, scores, route, mass, choose

MODEL = ROOT / "model"
RUNTIME = ROOT / "runtime"
SEEDS = [17, 41, 83]
VARIANTS = ["supervised", "reinforce", "hybrid"]


def release():
    options = []
    with (MODEL / "validation.csv").open() as f:
        for r in csv.DictReader(f):
            options.append(
                (
                    float(r["robust"]),
                    float(r["clean"]),
                    r["method"],
                    int(r["seed"]),
                    int(r["epoch"]),
                )
            )
    robust, clean, name, seed, epoch = max(options)
    head = f"{name}-{seed}.npz"
    shutil.copyfile(MODEL / head, RUNTIME / "head.npz")
    manifest = dict(
        version="1.0.0",
        checkpoint=head,
        epoch=epoch,
        validation_robust=robust,
        validation_clean=clean,
        sha256={
            k: hashlib.sha256((RUNTIME / k).read_bytes()).hexdigest()
            for k in ["head.npz", "tokenizer.json", "model.onnx"]
        },
    )
    (RUNTIME / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)
    return head


def inputs(task):
    d = dict(np.load(CACHE / (task + ".npz")))
    s = d["states"]
    d["hits"] = ((s & d["gold"][:, None]) == d["gold"][:, None])[:, RUNS]
    d["robust"] = d["hits"].all(2)
    d["core"] = core(s)
    return d


def strategies(d, logits):
    s = d["states"]
    values = mass(logits, s)[:, RUNS]
    clean = values[:, :, 0]
    stable = mass(logits, d["core"])
    csize = coverage(d["core"], logits.shape[1]).sum(2)
    return dict(
        Clean=clean.argmax(1),
        Mean=choose(values.mean(2), clean),
        Worst=choose(values.min(2), clean),
        Product=choose(np.log(values + 1e-25).sum(2), clean),
        Size=choose(csize, clean),
        Shared=choose(stable, clean),
    )


def action_features(d, logits):
    values = np.log1p(mass(logits, d["states"])[:, RUNS])
    covered = coverage(d["core"], logits.shape[1])
    csize = covered.sum(2)
    membership = (MASKS[:, None] >> np.arange(8)) & 1
    feats = [
        values[:, :, 0],
        values.mean(2),
        values.std(2),
        values.min(2),
        values.max(2),
        csize,
        np.log1p(mass(logits, d["core"])),
        (covered * logits[:, None]).sum(2),
    ]
    return np.concatenate([np.stack(feats, 2), np.broadcast_to(membership, (*csize.shape, 8))], 2)


def evaluate():
    head = release()
    records = {name: inputs(name) for name in TASKS}
    fit = slice(0, 1100)
    test = slice(1400, None)
    # A strong supervised action classifier with access to shared-set features.
    for d in records.values():
        d["logits"] = scores(d["x"], np.load(MODEL / "supervised-17.npz"))
        d["features"] = action_features(d, d["logits"])
    tree = HistGradientBoostingClassifier(
        max_iter=70, max_leaf_nodes=15, random_state=17, early_stopping=False
    )
    tree.fit(
        np.concatenate([d["features"][fit].reshape(-1, 16) for d in records.values()]),
        np.concatenate([d["robust"][fit].ravel() for d in records.values()]),
    )
    for name, d in records.items():
        robust = d["robust"]
        nominal = d["hits"][:, :, 0]
        selected = strategies(d, d["logits"])
        selected["Fixed"] = np.full(len(robust), choose(robust[fit].mean(0), nominal[fit].mean(0)))
        selected["Tree"] = (
            tree.decision_function(d["features"].reshape(-1, 16)).reshape(robust.shape).argmax(1)
        )
        selected["Oracle"] = choose(robust.astype(float), nominal.astype(float))
        for variant in VARIANTS:
            for seed in SEEDS:
                model = np.load(MODEL / f"{variant}-{seed}.npz")
                selected[f"{variant}{seed}"] = route(scores(d["x"], model), d["states"])
        selected["Release"] = route(scores(d["x"], np.load(RUNTIME / "head.npz")), d["states"])
        folder = MODEL / ("without-" + name)
        if (folder / "validation.csv").exists():
            with (folder / "validation.csv").open() as f:
                best = max(csv.DictReader(f), key=lambda r: (float(r["robust"]), float(r["clean"])))
            other = np.load(folder / (best["method"] + "-17.npz"))
            selected["Transfer"] = route(scores(d["x"], other), d["states"])
        np.savez_compressed(
            OUT / (name + "-actions.npz"), **{k: v[test] for k, v in selected.items()}
        )
        print(
            name,
            [
                (k, round(100 * robust[np.arange(len(v)), v][test].mean(), 2))
                for k, v in selected.items()
            ],
        )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        evaluate()
