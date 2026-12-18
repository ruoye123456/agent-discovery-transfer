"""Runtime for a fixed panel of eight local retrieval modules."""

import hashlib
import json
from pathlib import Path
import numpy as np
from discovery.inference.encode import init, encode
from discovery.inference.engine import TOOLS, RUNS, SETS, MASKS, execute, features
from discovery.inference.policy import choose, core, mass, scores

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


class Router:
    def __init__(self):
        self.manifest = json.loads((RUNTIME / "manifest.json").read_text())
        for name, want in self.manifest["sha256"].items():
            if hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest() != want:
                raise ValueError(f"Artifact mismatch: {name}")
        init(RUNTIME)
        with np.load(RUNTIME / "head.npz", allow_pickle=False) as f:
            self.model = dict(f)

    def recommend(self, question, documents, available=TOOLS, robust_weight=1.0):
        """Return positions in the caller's list. No labels or external network needed."""
        if not 4 <= len(documents) <= 20:
            raise ValueError("Supply 4 to 20 candidate passages")
        if not 0 <= robust_weight <= 1:
            raise ValueError("robust_weight must lie in [0,1]")
        available = set(available)
        if len(available) < 4 or available - set(TOOLS):
            raise ValueError("Supply at least four known modules")
        # Tie order for serving is independent of client ordering for distinct documents.
        order = sorted(
            range(len(documents)),
            key=lambda i: hashlib.sha256(
                (question + "|" + documents[i][0] + "|" + documents[i][1]).encode()
            ).digest(),
        )
        docs = [documents[i] for i in order]
        z = encode([question] + [t + " . " + v for t, v in docs])
        x, parts = features(question, docs, z)
        logits = scores(x, self.model)
        catalog = np.flatnonzero([all(TOOLS[j] in available for j in group) for group in SETS])
        use = np.unique(RUNS[catalog])
        path, bits = execute(parts, use)
        states = np.zeros(256, dtype="i")
        states[use] = bits
        robust = mass(logits, core(states)[catalog])
        clean = mass(logits, states[MASKS[catalog]])
        utility = robust_weight * robust + (1 - robust_weight) * clean
        best = catalog[choose(utility, clean if robust_weight else robust)]
        routes = [[order[j] for j in row] for row in path[np.searchsorted(use, RUNS[best])]]
        tools = [TOOLS[i] for i in SETS[best]]
        common = sorted(set.intersection(*map(set, routes)))
        return dict(
            robust_weight=robust_weight,
            version=self.manifest["version"],
            modules=tools,
            selected=routes[0],
            after_removal=dict(zip(tools, routes[1:])),
            stable=common,
            insufficient_common_evidence=len(common) < 2,
        )
