"""Paired cluster bootstrap by target profile, conditional on the fitted scores."""

import csv
from pathlib import Path
import numpy as np
from agentselect.retrieval.experiment import rows

labels = {r["query_id"]: r["agent_ids"][0] for r in rows("PartII/rankings")}
for folder in (Path("agentselect/results"), Path("agentselect/results/replication")):
    z = dict(np.load(folder / "ranks.npz"))
    targets = np.array([labels[q] for q in z["ids"]])
    with (folder / "clusters.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["group", "clusters", "method", "reference", "delta", "lo", "hi"])
        for name, mask in [("All", targets != ""), ("Seen", z["seen"]), ("Unseen", ~z["seen"])]:
            _, idx, n = np.unique(targets[mask], return_inverse=True, return_counts=True)
            for a, b in [
                ("Overlap", "Direct"),
                ("Discount", "Direct"),
                ("Discount", "Overlap"),
                ("Overlap", "Profile"),
            ]:
                diff = (z[a][mask] <= 10).astype(float) - (z[b][mask] <= 10)
                totals = np.bincount(idx, weights=diff)
                rng = np.random.default_rng(1220)
                vals = []
                for _ in range(100):
                    sel = rng.integers(len(n), size=(100, len(n)))
                    vals.extend(100 * totals[sel].sum(1) / n[sel].sum(1))
                w.writerow(
                    [
                        name,
                        len(n),
                        a,
                        b,
                        *np.round([diff.mean() * 100, *np.percentile(vals, [2.5, 97.5])], 2),
                    ]
                )
