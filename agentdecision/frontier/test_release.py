"""Offline invariants for the shipped predictions and joint readout."""

import csv
import json
import unittest

import numpy as np

from agentdecision.frontier.data import ROOT, controls, diagnostic
from agentdecision.frontier.evaluation.report import SPLITS, reference


class Release(unittest.TestCase):
    def test_interventions(self):
        observed = list(controls())
        for i, (q, n, p) in enumerate(diagnostic("blind")):
            batch = observed[4 * i : 4 * i + 4]
            self.assertTrue(all(row[0] == q for row in batch))
            for side, team in enumerate((n, p), 1):
                self.assertTrue(set(team) < set(batch[0][side]))
                self.assertEqual(len({tuple(row[side]) for row in batch[1:]}), 3)
            self.assertFalse(set(p) <= set(batch[0][1]))

    def test_readout(self):
        for name in ("duo", "trio"):
            cfg = json.loads((ROOT / "artifacts" / f"{name}.json").read_text())
            predictions = ROOT / "predictions"
            with np.load(predictions / f"{name}.npz") as model:
                for key in SPLITS:
                    z = cfg["bias"]
                    for m, w in cfg["weights"].items():
                        with np.load(predictions / f"{m}.npz") as scores:
                            z = z + w * scores[key]
                    np.testing.assert_allclose(model[key], z, atol=1e-10)
                    self.assertEqual(model[key].shape, reference(key)[0].shape)

    def test_trio_timing_parity(self):
        with (ROOT / "results/trio-time.csv").open() as f:
            calls = [int(row["yes"]) for row in csv.DictReader(f)]
        with np.load(ROOT / "predictions/trio.npz") as z:
            np.testing.assert_array_equal(calls, z["blind"].flatten() >= 0)


if __name__ == "__main__":
    unittest.main()
