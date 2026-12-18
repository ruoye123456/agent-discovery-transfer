"""Independent atomic skill paraphrases for compositional action supervision."""

import json
from concurrent.futures import ThreadPoolExecutor

from agentselect.data.rewrite import MODEL, call
from decision.generalist.data import ROOT, WORK

SECTORS = [
    "photo processing",
    "music production",
    "social networking",
    "online gaming",
    "smart home",
    "advertising",
    "banking",
    "geospatial analysis",
    "agriculture",
    "radio station",
    "event planning",
    "bicycle repair",
    "baking",
    "web design",
    "library management",
    "movie production",
    "accounting",
    "publishing",
    "robotics",
    "printing",
    "astronomy",
    "office productivity",
    "news aggregation",
    "landscaping",
    "meteorology",
    "clothing design",
    "mobile device management",
    "veterinary practice",
    "construction",
    "photography equipment",
    "sports journalism",
    "volunteer coordination",
]
PROMPT = """For a workflow platform in the given industry, invent 14 diverse realistic individual operations on external resources. For each write [imperative, capability, confusable]. Imperative is a short, specific user instruction starting with a verb requiring one external operation, e.g. 'pause the newsletter until Monday'. Capability is an agent skill description (use a paraphrase) sufficient for that operation. Confusable is an equally plausible skill involving the same subject but a different operation that CANNOT fulfill that request. Keep each field below 14 words. No explicit negatives, ability disclaimers or brands. Include equally many queries and edits, varied permissions and operations. Use natural everyday English. Respond only with an array of 14 arrays of 3 strings each."""


def gen(i):
    path = WORK / f"atom{i}.json"
    if path.exists():
        return json.loads(path.read_text())
    for _ in range(3):
        raw = call(
            "chat/completions",
            {
                "model": MODEL,
                "temperature": 0.8,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": SECTORS[i]},
                ],
            },
        )
        s = raw["choices"][0]["message"]["content"]
        try:
            a = json.loads(s[s.index("[") : s.rindex("]") + 1])
            if 10 <= len(a) <= 18 and all(
                isinstance(row, list)
                and len(row) == 3
                and all(isinstance(v, str) and v.strip() for v in row)
                and row[1] != row[2]
                for row in a
            ):
                path.write_text(json.dumps(a))
                return a
        except ValueError:
            pass
    raise RuntimeError(i)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        atoms = dict(zip(SECTORS, pool.map(gen, range(len(SECTORS)))))
    (ROOT / "atoms.json").write_text(json.dumps(atoms, indent=2) + "\n")
