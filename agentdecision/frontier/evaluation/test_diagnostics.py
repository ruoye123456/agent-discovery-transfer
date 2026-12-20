"""Check panel invariants and the reported metric construction offline."""

import json
import unittest

import numpy as np

from agentdecision.frontier.data import ROOT, diagnostic, norm
from agentdecision.frontier.evaluation.diagnostics import remote
from agentdecision.frontier.evaluation.insertion import OUTPUT, SETS, expanded, panels
from agentdecision.frontier.evaluation.transfer import ceiling


class Experiments(unittest.TestCase):
    def test_common_insertion(self):
        for s in [*SETS, "near-dev", "cross-dev"]:
            rows = list(expanded(s))
            for i, (q, n, p) in enumerate(diagnostic(s)):
                text, a, b = rows[i]
                self.assertEqual((q, n, p), (text, a[:2], b[:2]))
                self.assertEqual(a[2], b[2])
                self.assertEqual(len(set(map(norm, a + b))), 4)
                self.assertEqual(rows[i ^ 1][1:], (b, a))
            self.assertEqual(list(panels(s))[1::4], list(diagnostic(s)))

    def test_score_reconstruction(self):
        cfg = json.loads((ROOT / "artifacts/trio.json").read_text())
        for s in SETS:
            z = cfg["bias"]
            for k, w in cfg["weights"].items():
                with np.load(OUTPUT / f"{k}-insert.npz") as data:
                    z = z + w * data[s]
            with np.load(OUTPUT / "trio-insert.npz") as data:
                np.testing.assert_allclose(z, data[s])
            self.assertEqual(z[:, 0].shape, remote(s).shape)
            with np.load(OUTPUT / "trio.npz") as data:
                np.testing.assert_array_equal(z[:, 1] >= 0, data[s] >= 0)

    def test_threshold_ceiling(self):
        for scores in [np.ones((3, 2)), np.array([[0, 1], [2, 1], [0, 3]])]:
            brute = max(np.mean((scores >= t) == [0, 1]) for t in scores.ravel())
            self.assertAlmostEqual(brute, ceiling(scores))

    def test_resampling(self):
        with np.load(OUTPUT / "rematched.npz") as raw:
            j, same, close, l, r = raw["metadata"].T
            self.assertTrue(same[j == 3].all())
            self.assertTrue(close[j == 3].all())
            np.testing.assert_array_equal(
                5 * np.maximum(l, r) <= 6 * np.minimum(l, r), close
            )
            self.assertEqual(len(np.unique(raw["keys"][j == 3])), 2169)
