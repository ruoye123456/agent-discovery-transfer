"""Verify native inference, input-order invariance and live single-module outages."""

import json
from pathlib import Path
from discovery.inference.engine import TOOLS
from discovery.inference.router import Router

root = Path(__file__).resolve().parents[1]
example = json.loads((root / "example.json").read_text())
q = example["question"]
docs = [(d["title"], d["text"]) for d in example["documents"]]
router = Router()
r = router.recommend(q, docs)
assert len(set(r["selected"])) == 4
assert r["modules"] == router.recommend(q, docs[::-1])["modules"]
for tool in r["modules"]:
    remaining = set(TOOLS) - {tool}
    assert tool not in router.recommend(q, docs, remaining)["modules"]
print(json.dumps(r, indent=2))
