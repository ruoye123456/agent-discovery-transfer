"""Offline checks for proxy routing, pair alignment and the positive F1 score."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from decision.generalist.report import metrics, rows
from decision.go import connect


class ComparisonTest(unittest.TestCase):
    @patch("decision.go.getproxies", return_value={"https": "http://localhost:8899"})
    def test_tunnel_and_bypass(self, _):
        with (
            patch("decision.go.proxy_bypass", return_value=False),
            patch("decision.go.http.client.HTTPSConnection") as factory,
        ):
            client = connect()
            factory.assert_called_once_with("localhost", 8899, timeout=30)
            client.set_tunnel.assert_called_once_with("opencode.ai", 443)
        with (
            patch("decision.go.proxy_bypass", return_value=True),
            patch("decision.go.http.client.HTTPSConnection") as factory,
        ):
            client = connect()
            factory.assert_called_once_with("opencode.ai", timeout=30)
            client.set_tunnel.assert_not_called()

    def test_matched_predictions(self):
        data = [
            {"id": "a", "y": 0, "p": 0.5, "ms": 3},
            {"id": "b", "y": 1, "p": 0.9, "ms": 5},
            {"id": "b", "y": 0, "p": 0.1, "ms": 6},
            {"id": "a", "y": 1, "p": 0.7, "ms": 7},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preds.jsonl"

            def write(records):
                path.write_text("".join(json.dumps(x) + "\n" for x in records))

            write(data)
            ids, pred, ms = rows(path)
            self.assertEqual(ids, ["a", "b"])
            np.testing.assert_allclose(metrics(pred), [0.75, 0.8, 0.5])
            self.assertEqual(len(ms), 4)
            for invalid in [
                data[:-1],
                data + data[:1],
                [*data[:-1], dict(data[-1], p=-1)],
            ]:
                write(invalid)
                with self.assertRaises(ValueError):
                    rows(path)
