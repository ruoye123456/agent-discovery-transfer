"""Audit cached score matrices and build matched quality and timing tables."""

import csv
import json
from pathlib import Path

import numpy as np

from .full import OUT, summarize, tracks

RESULTS = Path(__file__).parent / "results"
NAMES = {
    "modern-v3": "ModernBERT v3 (BF16)",
    "modern-clean": "ModernBERT curated",
    "small-base": "Qwen3-Reranker 0.6B",
    "small-clean": "Reranker curated",
    "large-base": "Qwen3 4B Instruct",
    "large-clean": "4B curated",
    "duo": "Duo",
    "trio": "Trio",
    "kev": "Kev 0.8B",
    "chinese": "Chinese Decision 0.8B",
    "optiq": "MLX Decision 0.8B (port)",
    "d1": "LiquidAI d1-2B",
    "kev-reference": "Kev + action labels",
    "replay-causal": "Replay causal",
    "replay-bi": "Replay bidirectional",
    "expanded": "Expanded bidirectional",
    "scaled": "Scaled bidirectional",
    "noncausal-27b": "Noncausal 27B (3 GPUs)",
}


def intervals(pred, tests):
    # Sample paired requests with replacement within each source. Compress
    # requests with identical patterns of four binary outputs to 16 cells.
    rng = np.random.default_rng(291)
    with (RESULTS / "full-paired.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "baseline", "metric", "delta_pp", "lo95", "hi95"])
        for a, b in tests:
            if a not in pred or b not in pred:
                continue
            cells = np.zeros((5001, 16), dtype=int)
            for x, y in zip(pred[a], pred[b], strict=True):
                counts = np.bincount(
                    np.column_stack([x, y]) @ [8, 4, 2, 1], minlength=16
                )
                cells[0] += counts
                cells[1:] += rng.multinomial(len(x), counts / len(x), 5000)
            fp, tp, fp2, tp2 = (
                cells @ ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
            ).T
            n = cells.sum(1)
            delta = (
                (tp - fp - tp2 + fp2) / (2 * n),
                2 * tp / (n + tp + fp) - 2 * tp2 / (n + tp2 + fp2),
            )
            for k, d in zip(("accuracy", "f1"), delta, strict=True):
                writer.writerow(
                    [a, b, k, d[0] * 100, *np.percentile(d[1:] * 100, [2.5, 97.5])]
                )


def main(names):
    sets = tracks()
    records = []
    pred = {}
    for name in names:
        path = OUT / name
        timing = json.loads((path / "runtime.json").read_text())
        assert list(timing) == list(sets)
        pred[name] = []
        with np.load(path / "raw.npz") as data:
            for s, rows in sets.items():
                ms, elapsed = timing[s]
                assert (
                    len(ms) == 64
                    and np.isfinite(ms).all()
                    and min(ms) > 0
                    and elapsed > 0
                )
                z = data[s]
                assert z.shape == (len(rows), 2) and np.isfinite(z).all()
                pred[name].append(z >= float(data["threshold"]))
        summarize(name)
        with (path / "metrics.csv").open() as f:
            records.extend(csv.DictReader(f))
    with (RESULTS / "full.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    intervals(
        pred,
        [
            (a, b)
            for a in ("replay-bi", "expanded", "scaled")
            for b in (
                "kev-reference",
                "replay-causal",
                "replay-bi",
                "expanded",
                "modern-v3",
                "noncausal-27b",
                "modern-clean",
                "d1",
                "trio",
            )
            if a != b
        ],
    )
    with (RESULTS / "full.md").open("w") as f:
        print(
            "# AgentDecision • seven tracks\n\n[Protocol and model keys](../BENCHMARK.md) · [Unrounded CSV](full.csv) · [Paired differences](full-paired.csv)\n",
            file=f,
        )
        print(
            "Accuracy, positive F1, both teams correct and strict pair ranking are percentages. "
            "Latency is warmed batch-one eager inference, including tokenization and transfers. "
            "Throughput measures a separate batched pass. The overall latency sample gives each track 64 calls. "
            "The overall quality scores pool all decisions.\n",
            file=f,
        )
        for s in ["pooled", *sets]:
            block = [r for r in records if r["track"] == s]
            print(f"## {s} · {block[0]['decisions']} decisions\n", file=f)
            print(
                "| Model | Acc | F1 | FP | FN | Both | Rank | Median ms | p95 ms | Batched dec/s |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                file=f,
            )
            for r in sorted(block, key=lambda row: -float(row["accuracy"])):
                nums = [
                    f"{float(r[k]) * 100:.2f}"
                    for k in ("accuracy", "f1", "both", "strict_rank")
                ]
                speed = [
                    f"{float(r[k]):.2f}"
                    for k in ("median_ms", "p95_ms", "decisions_per_second")
                ]
                print(
                    "| "
                    + " | ".join(
                        [
                            NAMES[r["model"]],
                            *nums[:2],
                            r["fp"],
                            r["fn"],
                            *nums[2:],
                            *speed,
                        ]
                    )
                    + " |",
                    file=f,
                )
            if s != next(reversed(sets)):
                print(file=f)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or list(NAMES))
