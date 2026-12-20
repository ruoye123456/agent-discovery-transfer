"""Pair frozen local judges with all archived Go decision baselines by task ID."""

import json
import sys

import numpy as np

from agentdecision.frontier.evaluation.insertion import OUTPUT, frozen
from agentdecision.frontier.evaluation.report import ROOT, write
from decision.generalist.data import read
from decision.generalist.report import RES, metrics, rows
from decision.go import GEMINI, MODELS

SELECT = ("shared", "blind", "confirm")
ACTION = ("external", "challenges")


def predict(name):
    from agentdecision.frontier.run import encode, score

    model = frozen(name)
    data = {}
    for split in SELECT:
        cases = sorted(read(split), key=lambda r: r["id"])
        data[split + "_ids"] = [r["id"] for r in cases]
        data[split] = score(
            model, encode(model, [(r["task"], *r["skills"]) for r in cases])
        )
        print(split, len(cases), flush=True)
    np.savez_compressed(OUTPUT / f"{name}-go.npz", **data)


def archive(name, split):
    if split == "shared" and name in GEMINI:
        return rows(RES.parent.parent / "results" / f"{name}.jsonl", 128)
    suffix = "" if split == "blind" else "-" + split
    return rows(RES / f"{name}{suffix}.jsonl")


def report():
    configs = {
        m: json.loads((ROOT / f"artifacts/{m}.json").read_text())
        for m in ("duo", "trio")
    }
    members = list(configs["trio"]["weights"])
    predictions = {}
    times = {}
    tasks = set()
    for split, n in zip(SELECT + ACTION, [256, 192, 160, 96, 24], strict=True):
        ids, _, _ = archive(MODELS[0], split)
        assert len(ids) == n and tasks.isdisjoint(ids)
        tasks.update(ids)
        data = {}
        ms = {}
        for name in MODELS:
            keys, data[name], ms[name] = archive(name, split)
            assert keys == ids
        z = {}
        for m in members:
            if split in SELECT:
                with np.load(OUTPUT / f"{m}-go.npz") as a:
                    assert a[split + "_ids"].tolist() == ids
                    z[m] = a[split]
            else:
                keys = [r["id"] for r in read(split)]
                assert sorted(keys) == ids
                with np.load(OUTPUT / f"{m}.npz") as a:
                    z[m] = a[split][np.argsort(keys)]
            assert z[m].shape == (n, 2) and np.isfinite(z[m]).all()
        data["modern-clean"] = z["modern-clean"] >= float(
            np.load(OUTPUT / "modern-clean.npz")["threshold"]
        )
        for m, cfg in configs.items():
            data[m] = (
                cfg["bias"] + sum(w * z[k] for k, w in cfg["weights"].items()) >= 0
            )
        predictions[split] = data
        times[split] = ms

    for key, parts in [("AgentSelect", SELECT), ("pooled", SELECT + ACTION)]:
        predictions[key] = {
            k: np.concatenate([predictions[s][k] for s in parts]) for k in data
        }
        times[key] = {k: np.concatenate([times[s][k] for s in parts]) for k in MODELS}
    # Resample whole requests within each of the five original splits.
    rng = np.random.default_rng(315)
    pooled = predictions["pooled"]
    size = [len(predictions[s]["modern-clean"]) for s in SELECT + ACTION]
    indices = np.column_stack(
        [
            start + rng.integers(n, size=(5000, n))
            for start, n in zip(np.cumsum([0] + size), size)
        ]
    )
    draws = {k: metrics(a[indices]) for k, a in pooled.items()}
    intervals = []
    for local in ("modern-clean", "duo", "trio"):
        for go in MODELS:
            diff = metrics(pooled[local]) - metrics(pooled[go])
            bounds = np.quantile(draws[local] - draws[go], [0.025, 0.975], axis=0)
            intervals.append([local, go, *np.vstack([diff, bounds]).T.ravel()])
    write(
        "go_intervals.csv",
        "model baseline accuracy lo_acc hi_acc f1 lo_f1 hi_f1 both lo_both hi_both",
        intervals,
    )
    table = []
    for s, models in predictions.items():
        for k, a in models.items():
            table.append(
                [
                    s,
                    k,
                    a.size,
                    *metrics(a),
                    a[:, 0].sum(),
                    (~a[:, 1]).sum(),
                    np.median(times[s][k]) if k in MODELS else "",
                ]
            )
    write(
        "go_comparison.csv",
        "split model n accuracy yes_f1 both fp fn endpoint_median_ms",
        table,
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        predict(sys.argv[1])
