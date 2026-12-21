"""Seven source strata, checksummed examples and matched batch-one timings."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agentdecision.benchmark import stream
from agentdecision.frontier.run import batches, encode

from . import d1
from .experiment import metrics
from .hybrid import Hybrid
from .latency import Single
from .teachers import CACHE

OUT = CACHE / "full"
OUT.mkdir(exist_ok=True)


def tracks():
    sets = defaultdict(list)
    for key, s, i, y, r in stream():
        if y == 0:
            sets[s].append([r["task"], r["skills"]])
        else:
            assert r["task"] == sets[s][-1][0]
            sets[s][-1].append(r["skills"])
    assert sum(map(len, sets.values())) == 10881
    return sets


def load(name):
    if name == "noncausal-27b":
        from . import noncausal

        return noncausal.load()
    if name in ("duo", "trio"):
        cfg = json.loads(
            Path(f"agentdecision/frontier/artifacts/{name}.json").read_text()
        )
        parts = [(load(k)[0], w) for k, w in cfg["weights"].items()]
        return lambda rows: cfg["bias"] + sum(w * fn(rows) for fn, w in parts), 0.0
    if name == "d1":
        d1.verify()
        m = (
            d1.native()
            .from_pretrained(str(d1.BASE), dtype=torch.bfloat16, local_files_only=True)
            .cuda()
            .eval()
        )
        m.engine.token_budget = 1536
        torch.cuda.empty_cache()

        def infer(rows):
            if len(rows[0]) == 2:
                q, p = rows[0]
                return d1.probability(m.system_one(d1.state(q, p), d1.QUERY))
            return d1.predict(m, rows)

        return infer, 0.5
    if name == "optiq":
        from .optiq import Optiq

        model, t = Optiq().eval(), 0.0
    elif name in ("chinese", "kev"):
        model, t = Hybrid(name).eval(), 0.0
    elif name == "modern-v3":
        from agentdecision.frontier.model import Judge

        model, t = Judge("modern").eval(), -0.2
    elif name in (
        "modern-clean",
        "small-clean",
        "small-base",
        "large-clean",
        "large-base",
    ):
        from agentdecision.frontier.evaluation.insertion import frozen

        model = frozen(name).eval()
        t = json.loads(
            Path("agentdecision/frontier/artifacts/thresholds.json").read_text()
        )[name]
    else:
        sv = Single.load(name)
        model, t = sv.model, sv.threshold
    model.max_tokens = 2048

    def predict(rows):
        if len(rows[0]) == 2:
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=name != "modern-clean"
            ):
                return model(
                    torch.tensor([model.encode(*rows[0])], device="cuda")
                ).item()
        data = encode(model, rows)
        z = np.empty((len(rows), 2))
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=name != "modern-clean"
        ):
            for indices, x in batches(model, data, 24 if model.modern else 12):
                # Bound activations for long LiveMCPBench tool panels.
                limit = max(
                    1, (2400 if name.startswith("large") else 4096) // x.shape[1]
                )
                out = torch.cat([model(p) for p in x.split(limit)])
                z[indices] = out.float().reshape(-1, 2).cpu().numpy()
        return z

    return predict, t


def summarize(name):
    folder = OUT / name
    with (folder / "runtime.json").open() as f:
        timing = json.load(f)
    with np.load(folder / "raw.npz") as data:
        t = float(data["threshold"])
        rows = []

        def add(s, z, ms, seconds):
            acc, f1, fp, fn = metrics(z, t)
            p = z >= t
            rows.append(
                [
                    name,
                    s,
                    z.size,
                    acc,
                    f1,
                    fp,
                    fn,
                    ((p == [0, 1]).all(1)).mean(),
                    (z[:, 1] > z[:, 0]).mean(),
                    len(ms),
                    np.median(ms),
                    np.percentile(ms, 95),
                    z.size / seconds,
                ]
            )

        for s, (ms, seconds) in timing.items():
            add(s, data[s], ms, seconds)
        all_z = np.concatenate([data[s] for s in timing])
        assert all_z.size == 21762 and np.isfinite(all_z).all()
        add(
            "pooled",
            all_z,
            [value for ms, _ in timing.values() for value in ms],
            sum(x[1] for x in timing.values()),
        )
    print(rows[-1], flush=True)
    with (folder / "metrics.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "model",
                "track",
                "decisions",
                "accuracy",
                "f1",
                "fp",
                "fn",
                "both",
                "strict_rank",
                "timing_n",
                "median_ms",
                "p95_ms",
                "decisions_per_second",
            ]
        )
        out.writerows(rows)


@torch.inference_mode()
def main(name):
    if name == "noncausal-27b":
        for i, cap in enumerate((0.91, 0.91, 0.315)):
            torch.cuda.set_per_process_memory_fraction(cap, i)
    else:
        torch.cuda.set_per_process_memory_fraction(
            {"trio": 0.70, "duo": 0.35}.get(
                name, 0.55 if name.startswith("large") else 0.25
            )
        )
    sets = tracks()
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    predict, t = load(name)
    timing = {}
    raw = {}
    for s, rows in sets.items():
        if (folder / (s + ".npz")).exists():
            saved = np.load(folder / (s + ".npz"))
            assert float(saved["threshold"]) == t
            raw[s] = saved["z"]
            timing[s] = [saved["ms"].tolist(), float(saved["seconds"])]
            continue
        # One panel per timed call, with the same order for all models.
        ids = np.random.default_rng(291).choice(len(rows), 32, replace=False)
        sample = [(rows[i][0], p) for i in ids for p in rows[i][1:]]
        predict(rows[:12])
        for q, p in sample[:4]:
            predict([(q, p)])
        start = perf_counter()
        z = predict(rows)
        seconds = perf_counter() - start
        ms = []
        for q, p in sample:
            start = perf_counter()
            predict([(q, p)])
            ms.append(1000 * (perf_counter() - start))
        raw[s] = z
        timing[s] = [ms, seconds]
        np.savez(folder / (s + ".npz"), z=z, ms=ms, seconds=seconds, threshold=t)
        print(name, s, len(rows), metrics(z, t), seconds, np.median(ms), flush=True)
    np.savez(folder / "raw.npz", threshold=t, **raw)
    (folder / "runtime.json").write_text(json.dumps(timing))
    summarize(name)
    if name in ("optiq", "noncausal-27b"):
        action(name, predict, t)


def action(name, predict, t):
    from agentdecision.frontier.data import diagnostic
    from agentdecision.frontier.evaluation.report import ACTION

    rows = []
    for key in ACTION:
        examples = diagnostic(key)
        z = predict(examples)
        assert z.shape == (len(examples), 2) and np.isfinite(z).all()
        rows.append([key, name, z.size, *metrics(z, t)])
        print(rows[-1], flush=True)
    avg = np.mean([row[3:5] for row in rows], axis=0)
    with (Path(__file__).parent / "results" / (name + "-action.csv")).open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["split", "model", "decisions", "accuracy", "positive_f1", "fp", "fn"]
        )
        writer.writerows(rows)
        writer.writerow(["macro", name, "", *avg, "", ""])


if __name__ == "__main__":
    main(sys.argv[1])
