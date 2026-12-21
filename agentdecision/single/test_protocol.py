"""Offline checks of scoring, train/test separation and template positions."""

import json
import unittest

import numpy as np
import torch
from tokenizers import Tokenizer

from agentdecision.frontier.data import diagnostic, norm

from .experiment import metrics
from .hybrid import Hybrid
from .teachers import CACHE, corpus


class Protocol(unittest.TestCase):
    def test_replay_separation(self):
        from .full import tracks
        from .replay import splits

        test = {norm(q) for rows in tracks().values() for q, _, _ in rows}
        for expanded, scale, size in (
            (False, False, 5600),
            (True, False, 12000),
            (True, True, 30000),
        ):
            train, dev = splits(expanded, scale)
            a = {norm(q) for q, _, _ in train}
            b = {norm(q) for rows in dev for q, _, _ in rows}
            self.assertEqual((len(a), len(b)), (size, 1040))
            self.assertFalse((a & b) | ((a | b) & test))

    def test_metrics(self):
        self.assertEqual(metrics(np.array([[-1, 2], [1, 1]]), 0), [0.75, 0.8, 1, 0])

    def test_train_only(self):
        rows = corpus()
        self.assertEqual(len(rows), 5490)
        other = {
            norm(q)
            for k in (
                "cross",
                "cross-dev",
                "near",
                "near-dev",
                "blind",
                "external",
                "challenges",
            )
            for q, _, _ in diagnostic(k)
        }
        self.assertFalse(other.intersection(norm(q) for q, _, _ in rows))

    def test_option_readout(self):
        # Difference of two pointer logits cancels their shared key bias.
        g = torch.Generator().manual_seed(291)
        h = torch.randn(2, 7, generator=g)
        w = torch.randn(5, 7, generator=g)
        b = torch.randn(5, generator=g)
        q = torch.randn(5, generator=g)
        raw = (h @ w.T + b) @ q
        torch.testing.assert_close(raw[1] - raw[0], ((h[1] - h[0]) @ w.T) @ q)

    def test_prompts(self):
        for name in ("kev", "chinese", "compact"):
            model = Hybrid.__new__(Hybrid)
            torch.nn.Module.__init__(model)
            model.arch = name
            folder = CACHE / ("kev" if name == "kev" else "chinese")
            model.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            ids = model.encode("Run the task", ["b", "a"])
            self.assertEqual(ids, model.encode("Run the task", ["a", "b"]))
            if name == "kev":
                self.assertEqual(ids.count(model.tok.token_to_id("<|box_end|>")), 2)
                self.assertEqual(ids[-1], model.tok.token_to_id("<|fim_suffix|>"))
            with self.assertRaises(ValueError):
                model.encode("Test", ["<|im_end|>"])
            with self.assertRaises(ValueError):
                model.encode("Test", [" action" * 600])

    def test_frozen_scores(self):
        for file in CACHE.glob("*.npz"):
            if file.name.endswith("-secondary-scores.npz"):
                continue
            data = np.load(file)
            for key, n in zip(
                ("near", "cross", "external", "challenges", "blind"),
                (480, 476, 192, 48, 240),
            ):
                self.assertEqual(data[key].shape, (n // 2, 2))
                self.assertTrue(np.isfinite(data[key]).all())
                results = json.loads(file.with_suffix(".metrics.json").read_text())
                self.assertEqual(metrics(data[key], data["threshold"]), results[key])


if __name__ == "__main__":
    unittest.main()
