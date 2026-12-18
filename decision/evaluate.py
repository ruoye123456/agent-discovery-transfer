"""End-to-end single-request timings and paired task-level comparisons."""

import csv
import http.client
import json
import sys
import time
from pathlib import Path

import numpy as np

from decision.data import CACHE, examples, load
from decision.go import MODELS

ROOT = Path(__file__).parent / "results"


def benchmark():
    client = http.client.HTTPConnection("127.0.0.1", 8876, timeout=30)
    with (ROOT / "local.jsonl").open("w") as out:
        for qid, y, state in examples("dev-go") + examples("test-go"):
            start = time.perf_counter()
            client.request(
                "POST",
                "/decide",
                json.dumps(state),
                {"Content-Type": "application/json"},
            )
            r = client.getresponse()
            v = json.loads(r.read())
            assert r.status == 200 and type(v) is bool, v
            ms = round((time.perf_counter() - start) * 1000, 3)
            print(json.dumps({"id": qid, "y": y, "p": int(v), "ms": ms}), file=out)


def metric(a):
    tp = a[..., 1].sum(-1)
    fp = a[..., 0].sum(-1)
    n = a.shape[-2]
    return np.stack(
        [
            (tp + n - fp) / (2 * n),
            2 * tp / (n + tp + fp),
            ((a[..., 0] == 0) & (a[..., 1] == 1)).mean(-1),
        ],
        axis=-1,
    )


def report():
    from decision.service import Head

    tasks = load("test-go")
    ids = {r["id"]: i for i, r in enumerate(tasks)}
    hard = np.array([r["hard"] for r in tasks])
    ref = {tuple(r["gold"]) for r in load("ref")}
    unseen = np.array([tuple(r["gold"]) not in ref for r in tasks])
    expected = [(k, y) for k, y, _ in examples("dev-go") + examples("test-go")]
    orders = np.random.default_rng(19).integers(0, len(tasks), (5000, len(tasks)))
    rows = []

    def add(name, pred, ms=None, cut=None):
        row = {"model": name, "n": len(pred) * 2, "threshold": cut}
        row.update(zip(["accuracy", "f1", "both_correct"], metric(pred)))
        if ms is not None:
            row.update(
                p50_ms=np.median(ms),
                p95_ms=np.percentile(ms, 95),
                same_provider_swap_acc=metric(pred[hard])[0],
                other_swap_acc=metric(pred[~hard])[0],
                unseen_profile_acc=metric(pred[unseen])[0],
            )
            delta = metric(local[orders]) - metric(pred[orders])
            for i, key in enumerate(["accuracy", "f1"]):
                row[key + "_gap_low"], row[key + "_gap_high"] = np.quantile(
                    delta[:, i], [0.025, 0.975]
                )
        rows.append(row)
        print(name, metric(pred), row.get("p50_ms"), flush=True)

    for model in ["local", *MODELS]:
        path = ROOT / (model + ".jsonl")
        if not path.exists():
            continue
        raw = list(map(json.loads, path.read_text().splitlines()))
        assert [(r["id"], r["y"]) for r in raw] == expected, model
        dev, test = raw[: -2 * len(ids)], raw[-2 * len(ids) :]
        scores = np.zeros((len(ids), 2))
        for r in test:
            scores[ids[r["id"]], r["y"]] = r["p"]
        times = [r["ms"] for r in test]
        if model == "local":
            local = scores >= 0.5
            add(model, local, times)
        else:
            threshold = (
                max(
                    range(1, 100),
                    key=lambda x: (
                        sum((r["p"] >= x / 100) == r["y"] for r in dev),
                        -abs(x - 50),
                    ),
                )
                / 100
            )
            add(model, scores >= 0.5, times, 0.5)
            add(model + "-calibrated", scores >= threshold, times, threshold)
    test = load("test")
    positions = {r["id"]: i for i, r in enumerate(test)}
    indices = [positions[k] for k in ids]
    for suffix in ("", "-text"):
        x = np.load(CACHE / ("test" + suffix + ".npy"))
        head = Head(suffix)
        p = head(x.reshape(-1, x.shape[-1])).reshape(-1, 2)
        if not suffix:
            assert np.array_equal(local, p[indices])
        else:
            add("text-only-batched", p[indices])
        add("full-test" + suffix, p)
    print("hard, unseen", hard.sum(), unseen.sum())
    with (ROOT / "metrics.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    benchmark() if "--local" in sys.argv else report()
