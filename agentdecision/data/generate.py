"""Optional synthesis. Training and evaluation use the frozen JSON instead."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentselect.data.rewrite import MODEL, call

SECTORS = [
    "pottery studio",
    "ski resort",
    "water utility",
    "audiobook publisher",
    "fundraising",
    "drone survey",
    "bakery distribution",
    "wedding planning",
    "printing press",
    "wine inventory",
    "school meals",
    "equipment rental",
    "plant nursery",
    "laboratory scheduling",
    "cruise line",
    "graphic design",
    "coworking space",
    "gymnastics club",
    "dance academy",
    "dry cleaning",
    "package tracking",
    "art auctions",
    "online courses",
    "peer review journal",
    "stadium maintenance",
    "farming sensors",
    "ocean research",
    "architecture",
    "neighborhood alerts",
    "taxi dispatch",
    "conservation",
    "insurance claims",
    "theater production",
    "coffee subscriptions",
    "bookkeeping",
    "retail promotions",
    "newsroom",
    "dentist appointments",
    "vehicle inspection",
    "supply chain",
    "forest management",
    "archival catalog",
    "language school",
    "solar power",
    "telecom plans",
    "catering",
    "swimming pool",
    "team chat",
    "file storage",
    "data analytics",
    "room automation",
    "video editing",
    "weather reports",
    "billing",
    "online forums",
    "airport operations",
    "customer service",
    "textile factory",
    "podcast production",
    "civic government",
    "music festivals",
    "animal shelter",
    "repair shop",
    "photography",
    "marina operations",
    "home renovation",
    "freight railway",
    "fashion studio",
    "flower delivery",
    "public parks",
    "game development",
    "sporting events",
]
PROMPT = """Write 10 contrastive examples for the given industry. Return JSON only, an array of arrays of exactly five short English strings: [request A, request B, shared skill, skill A, skill B]. Both requests require two real external operations: the same initial operation and then a different action on the same type of object. Shared skill covers only the first operation. Skill A enables only A's second operation. Skill B enables only B's second operation. Make the two requests mutually incompatible with the other team's skills. Vary action pairs e.g. lookup vs change, status vs execute, source vs destination, draft vs send, reserve vs cancel. Write realistic natural end-user tasks with different phrasing, 10-22 words each. Use short paraphrased capability descriptions of 5-12 words without brands, no identifiers or explicit negatives. Never use letters A or B as labels. Avoid operations requiring unstated extra tools. Example ["Find my latest survey and archive it.","Locate the latest survey and export its responses.","Search the survey library by creation time.","Move a survey to the archive.","Download survey results as a spreadsheet."]."""

HARD_PROMPT = """Write ten near-miss contrasts in the requested industry as a valid JSON array, no markdown. Each item is an array of 5 short English strings [task X, task Y, shared skill, skill X, skill Y]. Each task asks for a lookup or retrieval followed by ONE precise operation. Both require the shared skill and exactly one corresponding skill. Focus on superficially nearly identical capabilities with high lexical overlap but incompatible outcomes. Skill X must not also cover Y and vice versa. In five pairs one skill reads the status, history, policy, estimate or eligibility of a change while the other actually performs that change. In the other five vary specific target, direction, recipient, time scope, permission level or file format. Vary which side is the active operation. Keep the skills equally specific. Tasks 10-20 words, skills 6-12 words. Make tasks sound natural. Avoid negative phrasing, disjunctions, labels, generic verbs and copying whole skills into tasks. Never refer to other items."""


def generate(i):
    p = Path("cache/ad") / f"{prefix}-{i}.json"
    if p.exists():
        return json.loads(p.read_text())
    for _ in range(3):
        raw = call(
            "chat/completions",
            {
                "model": MODEL,
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": SECTORS[i]},
                ],
            },
        )
        s = raw["choices"][0]["message"]["content"]
        try:
            data = json.loads(s[s.index("[") : s.rindex("]") + 1])
            rows = [
                r
                for r in data
                if isinstance(r, list)
                and len(r) == 5
                and all(isinstance(x, str) and x.strip() for x in r)
                and len(set(r)) == 5
            ]
            if len(rows) >= 8:
                p.write_text(json.dumps(rows[:10]))
                return rows[:10]
        except ValueError:
            pass
    raise RuntimeError(i)


if __name__ == "__main__":
    import sys

    hard = "--hard" in sys.argv
    prefix, prompt = ("near", HARD_PROMPT) if hard else ("sector", PROMPT)
    with ThreadPoolExecutor(5) as pool:
        data = dict(
            zip(SECTORS, pool.map(generate, range(50 if hard else len(SECTORS))))
        )
    Path(__file__).with_name("near.json" if hard else "contrasts.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
