"""Prepare auxiliary training contrasts. Never use a held sector for augmentation."""

import json
from pathlib import Path

from agentdecision.data.build import norm
from agentdecision.data.dialogues import build
from agentdecision.data.fetch import DATA
from agentdecision.data.squares import blocks
from decision.generalist.data import read


def prepare():
    build()
    banned = {norm(json.loads(r)["task"]) for r in (DATA / "benchmark.jsonl").open()}
    banned.update(
        norm(q)
        for split in ("train", "dev")
        for _, _, panel in blocks(split)
        for q, _, _ in panel
    )
    banned.update(
        norm(r["task"])
        for split in ("valid", "valid-plain", "external", "challenges")
        for r in read(split)
    )
    banned.update(
        norm(json.loads(r)["task"])
        for split in ("train", "dev")
        for r in (DATA / f"sgd-{split}.jsonl").open()
    )
    near = json.loads(Path(__file__).with_name("near.json").read_text())
    rows = []
    for sector in list(near)[:50]:
        for a, b, c, x, y in near[sector]:
            keys = {norm(a), norm(b)}
            if keys & banned or len(keys) != 2 or len(set(map(norm, (c, x, y)))) != 3:
                continue
            banned.update(keys)
            rows.extend([(a, [c, y], [c, x]), (b, [c, x], [c, y])])
    print(len(rows), "additional training pairs")
    (DATA / "hard.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    prepare()
