"""Optional synthesis of multi-step, counterbalanced role-binding examples."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentdecision.data.generate import SECTORS
from agentselect.data.rewrite import MODEL, call

PROMPT = """Create 12 hard test items about a given field in English for a software workflow. Output ONLY a JSON array of 12 arrays. Each item contains 5 strings [request A, request B, common capability, capability A, capability B]. Both requests must explicitly contain TWO clauses connected by 'and', require an initial concrete action followed by a second concrete operation. Both need the identical first step and exactly ONE of the last two capabilities. Each capability is a single clear software operation, a short capitalized sentence beginning with a verb ending in a period. The last two capabilities must be extremely similar (same head verb and noun or repeated important words), but mutually exclusive. Use synonyms in the user requests so that a keyword matcher fails. Request A must use capability A, request B capability B. Neither operation may imply the other. Use specific nouns and realistic user language. Requests 12-24 words, capabilities 6-12 words. No mention of labels, identifiers, explicit negations, or any brand. Each request MUST be complete and solvable by just the common plus its correct capability. All requests include 'and'. Vary surface forms. Follow the specified contrast theme strictly."""
THEMES = [
    "same operation but different target object, account or recipient",
    "change, execute or publish versus check feasibility, status, simulate or prepare without executing",
    "same verb and same object but different output format, channel, or scope of access",
    "opposing directions, source versus destination, or mutually exclusive resulting states",
]


def task(i):
    path = Path("cache/front") / f"bind-{i}.json"
    if path.exists():
        return json.loads(path.read_text())
    for _ in range(3):
        resp = call(
            "chat/completions",
            {
                "model": MODEL,
                "temperature": 0.75,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": SECTORS[i % 50] + ": " + THEMES[i % 4]},
                ],
            },
        )
        raw = resp["choices"][0]["message"]["content"]
        try:
            data = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
            valid = [
                r
                for r in data
                if isinstance(r, list)
                and len(r) == 5
                and all(isinstance(x, str) and x.strip() for x in r)
                and len(set(r)) == 5
                and all(" and " in q.lower() for q in r[:2])
            ]
            if len(valid) >= 6:
                path.write_text(json.dumps(valid[:12]))
                return valid[:12]
        except ValueError:
            pass
    return []


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(task, range(80)))
    (Path(__file__).parent.parent / "samples/binding.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
