"""Freeze curation on training data only. No test model or Jev scores."""

import json
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer

from agentdecision.frontier.data import ROOT, norm


def screen():
    batches = json.loads((ROOT / "samples" / "binding.json").read_text())
    origin = {tuple(r[2:]): i for i, b in enumerate(batches) for r in b}
    blocks = [r for b in batches for r in b]
    rewrites = json.loads((ROOT / "samples" / "paraphrases.json").read_text())
    groups = defaultdict(list)
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [x for r in rewrites for x in r]
    )
    sim = lambda i, j: vectors[i].multiply(vectors[j]).sum()
    for i, r in enumerate(rewrites):
        a, b, _, x, y = range(5 * i, 5 * i + 5)
        mismatch = sim(a, x) + sim(b, y) <= sim(a, y) + sim(b, x) and sim(b, x) > sim(
            b, y
        )
        groups[origin[tuple(r[2:])]].append(mismatch)
    excluded = {8, 11, 22, 27, 34, 44, 72}
    bad = {k for k, g in groups.items() if sum(g) > len(g) / 2}
    print("batches with alignment failures", sorted(bad))
    rows = []
    seen = set()
    for key, candidates in [("paraphrases", rewrites), ("binding", blocks)]:
        ids = json.loads((ROOT / "samples" / f"keep-{key}.json").read_text())
        start = len(rows)
        for i in ids:
            row = candidates[i]
            k = origin[tuple(row[2:])]
            if k in excluded or (key == "paraphrases" and k in bad):
                continue
            q = set(map(norm, row[:2]))
            if len(q) != 2 or seen & q:
                continue
            seen.update(q)
            rows.append([key, i])
        print(key, len(rows) - start)
    (ROOT / "samples" / "curated.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    screen()
