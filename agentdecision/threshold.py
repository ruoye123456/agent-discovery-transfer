"""Report descriptive pair-count ceilings from archived scores. No fitted models."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def best_count(scores):
    """Maximum overlap of intervals (negative, positive], preserving score ties."""
    negative, positive = scores.T
    ordered = negative < positive
    cuts = np.unique(scores)
    # Count starts and ends strictly below each candidate cutoff.
    starts = np.searchsorted(np.sort(negative[ordered]), cuts)
    ends = np.searchsorted(np.sort(positive[ordered]), cuts)
    return int((starts - ends).max(initial=0))


def both(scores, threshold):
    negative, positive = scores.T
    return int(((negative < threshold) & (threshold <= positive)).sum())


def summarize(model, sample, scores, threshold, subsets=None, sectors=None):
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in {sample}")
    strict = int((scores[:, 0] < scores[:, 1]).sum())
    fixed = both(scores, threshold)
    best = best_count(scores)
    assert fixed <= best <= strict <= len(scores)
    row = [model, sample, len(scores), strict, fixed, best, best - fixed, strict - best]
    if subsets is None:
        return row + ["", "", ""]

    # Omit each sector in turn and recompute the single-cutoff ceiling.
    assert len(np.unique(sectors)) == 12 and len(sectors) == len(scores)
    gaps = []
    for sector in np.unique(sectors):
        keep = sectors != sector
        gaps.append(both(subsets[keep], threshold) - best_count(scores[keep]))
    return row + [both(subsets, threshold), min(gaps), max(gaps)]


def rows():
    with (RESULTS / "index.csv").open() as file:
        manifest = list(csv.DictReader(file))
    # Original v3 is the last model in report.py. Exclude the historical tail.
    with np.load(RESULTS / "logits.npz") as data:
        scores = data["scores"][: len(manifest), 7].astype(float)
    multi = np.array([int(row["skills"]) > 1 for row in manifest])
    sources = np.array([row["source"] for row in manifest])
    yield summarize("v3", "all", scores, -0.2)
    yield summarize("v3", "1", scores[~multi], -0.2)
    yield summarize("v3", "2+", scores[multi], -0.2)
    for name in dict.fromkeys(sources):
        yield summarize("v3", name, scores[sources == name], -0.2)

    # Same sector order as frontier/evaluation/report.py and data/squares.py.
    groups = {
        "blind": ("Dock", np.repeat(np.arange(12), 10)),
        "near": ("NearAction", np.repeat(np.arange(12), 20)),
        "cross": ("CrossAction", np.array([
            row["group"] for row in manifest if row["source"] == "CrossAction"
        ])),
    }
    with np.load(ROOT / "frontier/predictions/trio-insert.npz") as data:
        for split, (track, sectors) in groups.items():
            # Panel order: full three skills, original two, two other subsets.
            z = data[split]
            assert z.shape == (len(sectors), 4, 2) and np.isfinite(z).all()
            yield summarize("Trio", track + "-2", z[:, 1], 0)
            yield summarize("Trio", track + "-3", z[:, 0], 0, z.max(axis=1), sectors)


if __name__ == "__main__":
    records = list(rows())
    with (RESULTS / "threshold.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            "model sample requests strict_wins both_fixed both_ceiling max_net_gain "
            "strict_wins_minus_ceiling subset_both subset_minus_ceiling_drop_one_min "
            "subset_minus_ceiling_drop_one_max".split()
        )
        writer.writerows(records)
