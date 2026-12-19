import json
import unittest

from agentdecision.curriculum.tag import ROOT, TAGS, items
from agentdecision.data.build import norm
from agentdecision.data.fetch import DATA
from agentdecision.data.squares import blocks
from decision.generalist.data import read


class Check(unittest.TestCase):
    def test_tags(self):
        rows = list(map(json.loads, TAGS.read_text().splitlines()))
        self.assertEqual(len(rows), 500)
        self.assertEqual([r["key"] for r in rows], [k for k, _ in items()])
        self.assertEqual(len({r["key"] for r in rows}), 500)
        for r in rows:
            self.assertEqual(set(r), {"key", "scope", "state", "conflict"})
            self.assertTrue(
                all(isinstance(r[k], bool) for k in ("scope", "state", "conflict"))
            )

    def test_holdout(self):
        used = {
            norm(r["task"])
            for k in ["train", "valid", "valid-plain", "test", "external", "challenges"]
            for r in read(k)
        }
        used.update(norm(r[0]) for r in json.loads((DATA / "hard.json").read_text()))
        used.update(
            norm(q)
            for split in ["train", "dev", "test"]
            for _, _, rows in blocks(split)
            for q, n, p in rows
        )
        used.update(
            norm(r["task"])
            for k in ["benchmark", "sgd-dev", "sgd-train"]
            for r in map(json.loads, (DATA / (k + ".jsonl")).read_text().splitlines())
        )
        hold = json.loads((ROOT / "holdout.json").read_text())
        qs = [norm(q) for g in hold.values() for r in g for q in r[:2]]
        self.assertEqual(len(qs), 440)
        self.assertEqual(len(set(qs)), 440)
        self.assertFalse(used.intersection(qs))
        self.assertFalse(
            set(hold).intersection(
                json.loads((ROOT.parent / "data/near.json").read_text())
            )
        )
