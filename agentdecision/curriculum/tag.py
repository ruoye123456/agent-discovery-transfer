"""Optional training-only taxonomy annotation via OpenCode Go."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decision.go import connect

ROOT = Path("agentdecision/curriculum")
TAGS = ROOT / "training-tags.jsonl"
PROMPTS = {
    "scope": "Do the two operations differ subtly in target, destination, permissions, direction, output format or duration while otherwise doing much the same thing?",
    "state": "Is one operation read-only (such as checking status, eligibility, history or viewing data) while the other actually changes state or carries out an external action?",
    "conflict": "Do the operations have opposing effects on the same kind of object, such as enable versus disable, add versus remove or reserve versus cancel?",
}


def items():
    rows = json.loads(Path("cache/ad/hard.json").read_text())
    for _, a, b in rows[::2]:
        ops = sorted([a[1], b[1]])
        yield hashlib.sha256(json.dumps(ops).encode()).hexdigest(), ops


def tag(item):
    key, ops = item
    body = json.dumps(
        {
            "model": "jev-1.16",
            "state": {"operations": ops},
            "questions": {
                k: {"type": "noul", "instructions": v} for k, v in PROMPTS.items()
            },
        }
    )
    for i in range(4):
        c = connect()
        try:
            c.request(
                "POST",
                "/inference/go/systemone/v1/systemone",
                body,
                {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ["OPENCODE_API_KEY"],
                    "User-Agent": "agent-discovery-evaluation/1.0",
                    "x-opencode-session": "operation-taxonomy",
                },
            )
            r = c.getresponse()
            raw = r.read()
            if r.status in (401, 402, 403, 429):
                raise RuntimeError(r.status)
            if r.status != 200:
                raise ValueError(r.status)
            d = json.loads(raw)["answers"]
            return dict(key=key, **{k: d[k]["noul"] >= 0.5 for k in PROMPTS})
        except (OSError, ValueError, KeyError):
            if i == 3:
                raise
            time.sleep(2**i)
        finally:
            c.close()


if __name__ == "__main__":
    done = (
        {r["key"] for r in map(json.loads, TAGS.read_text().splitlines())}
        if TAGS.exists()
        else set()
    )
    todo = [t for t in items() if t[0] not in done]
    with TAGS.open("a") as f, ThreadPoolExecutor(5) as pool:
        for i in range(0, len(todo), 5):
            for r in pool.map(tag, todo[i : i + 5]):
                print(json.dumps(r), file=f, flush=True)
