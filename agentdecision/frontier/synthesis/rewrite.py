"""Training-only operation-to-request transformations. Model sees no evaluation text."""

import json
from concurrent.futures import ThreadPoolExecutor

from agentdecision.frontier.data import ROOT, WORK, norm
from agentselect.data.rewrite import MODEL, call

PROMPT = """Write short user requests to exercise a software assistant. Input is a list of triples [common skill, operation 1, operation 2]. For each triple, produce a pair of requests. Request 1 needs common skill followed by operation 1. Request 2 needs common skill followed by operation 2. Preserve all important details, avoid any extra steps, never state a request as a question about capability. If a triple has vague/ambiguous overlapping skills, or operation 1 or 2 could cover both requests, return null for that item. Each request must be independently understandable. Make them difficult to match by keyword overlap. Paraphrase action verbs and objects, use idioms or indirect ways to specify the outcome, mention concrete scenario details like names, preserve technical distinctions. Keep final requests natural, 10-22 words each. Use DIFFERENT vocabulary from the skills. Return only one JSON array of [request 1, request 2] pairs or nulls in input order, one per input triple."""


def transform(batch):
    idx, triples = batch
    path = WORK / f"rewrite-{idx}.json"
    if path.exists():
        return json.loads(path.read_text())
    for _ in range(3):
        resp = call(
            "chat/completions",
            {
                "model": MODEL,
                "temperature": 0.65,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps(triples)},
                ],
            },
        )
        s = resp["choices"][0]["message"]["content"]
        try:
            answers = json.loads(s[s.index("[") : s.rindex("]") + 1])
        except ValueError:
            continue
        if len(answers) != len(triples):
            continue
        rows = []
        for q, triple in zip(answers, triples):
            if (
                isinstance(q, list)
                and len(q) == 2
                and all(isinstance(v, str) and len(v.split()) >= 6 for v in q)
                and norm(q[0]) != norm(q[1])
            ):
                rows.append(q + triple)
        path.write_text(json.dumps(rows))
        return rows
    return []


if __name__ == "__main__":
    batches = [
        [r[2:] for r in b]
        for i, b in enumerate(
            json.loads((ROOT / "samples" / "binding.json").read_text())
        )
        if i not in (27, 34, 44)
    ]
    with ThreadPoolExecutor(5) as pool:
        data = [r for rows in pool.map(transform, enumerate(batches)) for r in rows]
    (ROOT / "samples" / "paraphrases.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
