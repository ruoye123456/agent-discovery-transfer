"""Release both continuations, preserve original experiment results and baseline."""

import hashlib
import json
import shutil
import sys

import numpy as np

from agentdecision.curriculum.tag import ROOT
from agentdecision.report import OUT, WORK, groups, metrics, write

NAMES = ["lora-square", "lora-uniform", "lora-tagged", "lora-robust"]


def package():
    meta = json.loads((ROOT.parent / "model/config.json").read_text())
    packed = {}
    validation = {}
    for name in NAMES[1:]:
        dest = ROOT / name
        dest.mkdir(exist_ok=True)
        path = dest / "update.safetensors"
        shutil.copyfile(WORK / f"{name}.safetensors", path)
        shutil.copy(ROOT.parent / "model/NOTICE", dest / "NOTICE")
        with np.load(WORK / f"{name}.npz") as d:
            cfg = {k: meta[k] for k in ("base", "tokenizer")}
            cfg.update(
                mode=name,
                epoch=int(d["epoch"]),
                threshold=float(d["threshold"]),
                update=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            packed[name + "-dev"] = d["scores"]
            ok = (d["scores"] >= cfg["threshold"]) == [0, 1]
            validation[name] = float(
                np.mean([x.mean() for x in np.split(ok, [200, 400, 988])])
            )
        (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        packed[name] = np.load(WORK / f"{name}-pred.npz")["logits"].astype(np.float16)
    np.savez_compressed(ROOT / "predictions.npz", **packed)
    selected = max(validation, key=validation.get)
    (ROOT / "selection.json").write_text(
        json.dumps({"selected": selected, "validation": validation}, indent=2) + "\n"
    )


def report():
    sources, clusters = groups()
    hard = np.load(ROOT / "near-test.npz")
    data = np.load(ROOT / "predictions.npz")
    original = np.load(OUT / "logits.npz")["scores"][:, -1]
    sectors = json.loads((ROOT / "holdout.json").read_text())
    labels = np.array(
        [k for k in list(sectors)[10:] for _ in range(2 * len(sectors[k]))]
    )
    rows = []
    cis = []
    for s in [*dict.fromkeys(sources), "NearAction"]:
        hit = []
        mask = sources == s
        group = labels if s == "NearAction" else clusters[mask]
        for name in NAMES:
            base = name == NAMES[0]
            directory = ROOT.parent / "model" if base else ROOT / name
            t = json.loads((directory / "config.json").read_text())["threshold"]
            z = (
                hard[name]
                if s == "NearAction"
                else (original if base else data[name])[mask].astype(float)
            )
            rows.append([s, name, *metrics(z, t, 1.0)[:6]])
            hit.append(((z >= t) == [0, 1]).mean(1))
        rng = np.random.default_rng(43)
        _, inv, count = np.unique(group, return_inverse=True, return_counts=True)
        comparisons = [(k, j) for k in [1, 2, 3] for j in range(k)]
        delta = np.stack(
            [np.bincount(inv, weights=hit[k] - hit[j]) for k, j in comparisons], 1
        )
        samples = []
        for _ in range(50):
            idx = rng.integers(len(count), size=(100, len(count)))
            samples.append(delta[idx].sum(1) / count[idx].sum(1)[:, None])
        for col, (k, j) in enumerate(comparisons):
            cis.append(
                [
                    s,
                    NAMES[k],
                    NAMES[j],
                    (hit[k] - hit[j]).mean(),
                    *np.percentile(np.concatenate(samples)[:, col], [2.5, 97.5]),
                ]
            )
    write("../curriculum/scores.csv", "source model n accuracy yes_f1 both fp fn", rows)
    write(
        "../curriculum/gains.csv", "source model reference accuracy_delta low high", cis
    )


if __name__ == "__main__":
    if "--pack" in sys.argv:
        package()
    else:
        report()
