"""Match all numeric table rows in the final PDF to ranks and export ARIS claims."""

import json
import re
import subprocess
from pathlib import Path
import numpy as np

pdf = subprocess.check_output(["pdftotext", "-layout", "agentselect/paper/main.pdf", "-"], text=True)
assert "??" not in pdf
claims = []
checks = []
for stem in ["primary", "repeat", "scores", "cold", "holdouts", "external"]:
    lines = Path("agentselect/paper/" + stem + ".tex").read_text().splitlines()
    for line in lines:
        name = line.split("&")[0].strip()
        vals = re.findall(r"\d+\.\d\d", line)
        assert len(vals) == 9
        assert re.search(r"\s+".join(map(re.escape, vals)), pdf), (stem, name, vals)
        if stem in ["primary", "repeat"]:
            folder = "agentselect/results/" + ("replication/" if stem == "repeat" else "")
            data = np.load(folder + "ranks.npz")
            groups = [
                (data, m) for m in [np.ones(len(data["seen"]), bool), data["seen"], ~data["seen"]]
            ]
            method = (
                name.replace("TF--IDF", "TFIDF")
                .replace("Plain", "Overlap")
                .replace("Weighted", "Discount")
                .replace(" alone", "Only")
            )
        else:
            method = name
            groups = []
            for t in {
                "scores": ["source", "replicationsource", "blocked"],
                "cold": ["source+", "source-", "replicationsource-"],
                "holdouts": ["replicationsource+", "blocked", "confirmblocked"],
                "external": ["mule", "mule=", "mule*"],
            }[stem]:
                data = dict(np.load("agentselect/results/" + t.rstrip("+-=*") + ".npz"))
                mask = np.ones(len(data["ids"]), bool)
                if t.endswith("+"):
                    mask = data["seen"]
                if t.endswith("-"):
                    mask = ~data["seen"]
                if t.startswith("mule"):
                    mask = ~data["edited"]
                    if t.endswith("="):
                        mask &= np.isin(data["ids"], data["ids"][data["edited"]])
                    if t.endswith("*"):
                        mask = data["edited"]
                    data["Dense"] = np.load("agentselect/results/dense.npz")["rank"]
                groups.append((data, mask))
        expected = []
        for data, mask in groups:
            r = data[method][mask]
            expected.extend(
                [
                    100 * np.count_nonzero(r == 1) / len(r),
                    100 * np.count_nonzero(r <= 10) / len(r),
                    100 * np.sum(1 / r[r <= 10]) / len(r),
                ]
            )
        assert np.max(np.abs(np.array(vals, float) - expected)) <= 0.00500001
        for j, v in enumerate(vals):
            key = f"{stem} {name} {j}"
            checks.append(key + " = " + format(expected[j], ".2f"))
            claims.append(dict(id=key, value=v, source="research/recomputed.txt"))
Path("agentselect/research/claims.json").write_text(json.dumps(claims, indent=2) + "\n")
Path("agentselect/research/recomputed.txt").write_text("\n".join(checks) + "\n")
print(len(claims), "cells checked against PDF and rank arrays")
