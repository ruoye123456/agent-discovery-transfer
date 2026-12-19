import json
import unittest

from agentdecision.benchmark import stream
from agentdecision.data.build import norm
from agentdecision.data.fetch import DATA
from agentdecision.data.squares import blocks
from decision.generalist.data import read


def key(panel):
    return tuple(sorted(map(norm, panel)))


class Integrity(unittest.TestCase):
    def test_squares(self):
        seen = set()
        for split in ("train", "dev", "test"):
            current = set()
            for sector, _, ((a, n, p), (b, x, y)) in blocks(split):
                self.assertEqual((n, p), (y, x))
                self.assertNotEqual(key(n), key(p))
                self.assertNotEqual(norm(a), norm(b))
                current.add(sector)
            self.assertFalse(seen & current)
            seen.update(current)

    def test_frozen(self):
        tasks = set()
        panels = set()

        def add(q, n, p):
            tasks.add(norm(q))
            panels.update([key(n), key(p)])

        for split in ("train", "adapt", "valid", "valid-plain"):
            for r in read(split):
                add(r["task"], *r["skills"])
        for split in ("train", "dev"):
            for _, _, block in blocks(split):
                for r in block:
                    add(*r)
            for line in (DATA / f"sgd-{split}.jsonl").read_text().splitlines():
                r = json.loads(line)
                add(r["task"], *r["skills"])
        for row in json.loads((DATA / "hard.json").read_text()):
            add(*row)
        ids = set()
        pairs = {}
        for uid, s, q, y, r in stream():
            self.assertNotIn(uid, ids)
            ids.add(uid)
            k = key(r["skills"])
            self.assertNotIn(k, panels)
            if not y:
                self.assertNotIn(norm(r["task"]), tasks)
                tasks.add(norm(r["task"]))
                pairs[s, q] = k
            else:
                self.assertEqual(len(pairs[s, q]), len(k))
                self.assertNotEqual(pairs[s, q], k)
        self.assertEqual(len(pairs), 10881)
        self.assertEqual(len(ids), 21762)
