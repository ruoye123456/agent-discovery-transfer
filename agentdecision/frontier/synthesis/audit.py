"""Reject ambiguous generator output before the second training condition."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from agentdecision.frontier.data import ROOT, WORK
from agentselect.data.rewrite import call

PROMPT = """Audit synthetic workflow examples for mislabeled data. Each numbered item is [id, request A, request B, shared ability, ability A, ability B]. Two teams have shared + A and shared + B respectively. Check all FOUR cells. Keep an item only if (1) team A can satisfy all of request A and team B cannot, AND (2) team B can satisfy all of request B and team A cannot. Ordinary reasoning is free. A missing external operation fails. Be strict about mutually exclusive targets, actions, direction or permission. Reject if requests are nearly identical in meaning, mismatched or shifted, or either requires both unique abilities. Reject if shared alone can do an entire request. A redundant shared ability is OK. Output ONLY a JSON array containing the integer IDs of valid items in order. If none pass return []."""


def dataset(name):
    data = json.loads((ROOT / "samples" / (name + ".json")).read_text())
    return [r for b in data for r in b] if name == "binding" else data


def run(name):
    data = dataset(name)

    def audit(i):
        path = WORK / f"keep-{name}-{i}.json"
        if path.exists():
            return json.loads(path.read_text())
        batch = [[j, *data[j]] for j in range(i, min(i + 12, len(data)))]
        for _ in range(3):
            r = call(
                "chat/completions",
                {
                    "model": "glm-5.3-flash",
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": PROMPT},
                        {"role": "user", "content": json.dumps(batch)},
                    ],
                },
            )
            s = r["choices"][0]["message"]["content"]
            try:
                ids = json.loads(s[s.index("[") : s.rindex("]") + 1])
            except ValueError:
                continue
            if isinstance(ids, list) and all(
                type(j) == int and i <= j < i + len(batch) for j in ids
            ):
                path.write_text(json.dumps(ids))
                return ids
        return []

    with ThreadPoolExecutor(5) as pool:
        kept = sorted(
            {j for ids in pool.map(audit, range(0, len(data), 12)) for j in ids}
        )
    print(name, len(data), len(kept))
    (ROOT / "samples" / f"keep-{name}.json").write_text(json.dumps(kept) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
