"""Generate a fixed independent English action challenge without training examples."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentselect.data.rewrite import MODEL, call
from decision.generalist.data import ROOT

TOPICS = [
    "university services",
    "warehousing",
    "a museum",
    "public transport",
    "a food delivery company",
    "a gym",
    "a video streaming site",
    "an online bookstore",
    "a hotel",
    "a code hosting platform",
    "a car rental company",
    "a translation agency",
]
PROMPT = """Write eight diverse realistic multi-step tasks in the requested sector. For each produce [task, skillA, skillB, wrongB]. Each task is a natural user instruction under 30 words requiring exactly two external actions A and B. SkillA and skillB must be short self-contained capability descriptions under 16 words each, jointly sufficient. WrongB is a realistic related skill which cannot do action B, making the task impossible. Use varied paraphrases, concise ordinary English without names of products or tools. Make all four fields strings. No sensitive information. No self-references, labels, or commentary. Return only a JSON array of eight arrays."""


def generate(i):
    target = Path(f"cache/generalist/sector{i}.json")
    if target.exists():
        return json.loads(target.read_text())
    for _ in range(3):
        raw = call(
            "chat/completions",
            {
                "model": MODEL,
                "temperature": 0.6,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": TOPICS[i]},
                ],
            },
        )
        s = raw["choices"][0]["message"]["content"]
        try:
            a = json.loads(s[s.index("[") : s.rindex("]") + 1])
            if len(a) == 8 and all(
                isinstance(row, list)
                and len(row) == 4
                and all(isinstance(v, str) and v.strip() for v in row)
                and row[2] != row[3]
                for row in a
            ):
                target.write_text(json.dumps(a))
                return a
        except ValueError:
            pass
    raise RuntimeError(i)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        cases = [r for batch in pool.map(generate, range(len(TOPICS))) for r in batch]
    (ROOT / "external.json").write_text(json.dumps(cases, indent=2) + "\n")
