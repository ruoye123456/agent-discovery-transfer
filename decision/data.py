"""Deterministic paired, closed-catalog capability test from AgentSelect Part II."""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

CACHE = Path("cache/decision")
CACHE.mkdir(parents=True, exist_ok=True)


def read(path):
    with open("Dataset/" + path + ".jsonl") as stream:
        yield from map(json.loads, stream)


def digest(s):
    return hashlib.sha256(("decision-v1/" + s).encode()).hexdigest()


def description(t, doc):
    name = t.strip("<>").replace("&&", " / ")
    text = " ".join(doc.split("Api Description:")[-1].split())[:180]
    return name + " — " + text if text else name


def make():
    profiles = {x["agent_id"]: sorted(set(x["tools"])) for x in read("PartII/agents")}
    labels = {
        x["query_id"]: profiles[x["agent_ids"][0]]
        for x in read("PartII/rankings")
        if len(x["agent_ids"]) == 1
    }
    docs = {x["name"]: description(x["name"], x["description"]) for x in read("tools")}
    pool = sorted(
        {t for v in profiles.values() for t in v if t.startswith("<<") and t in docs}
    )
    by_provider = defaultdict(list)
    for t in pool:
        by_provider[t.split("&&")[0]].append(t)
    splits = defaultdict(list)
    seen = set()
    for row in read("PartII/queries"):
        qid = row["query_id"]
        q, sep, _ = row["query"].partition("Begin!")
        task = " ".join(q.removeprefix("User:").split())
        gold = labels.get(qid, [])
        if (
            not sep
            or "AI:" in task
            or not 30 <= len(task) <= 700
            or not 1 <= len(gold) <= 6
            or any(t not in docs for t in gold)
        ):
            continue
        group = digest(re.sub("[^a-z]+", " ", task.lower()).strip())
        if group in seen:
            continue
        seen.add(group)
        fold = int(group[:8], 16) % 100
        split = (
            "ref"
            if fold < 72
            else "train"
            if fold < 90
            else "dev"
            if fold < 95
            else "test"
        )
        rng = random.Random(group)
        drop = rng.choice(gold)
        near = [t for t in by_provider[drop.split("&&")[0]] if t not in gold]
        hard = bool(near) and rng.random() < 0.65

        def distractor(rng=rng, gold=gold):
            while True:
                t = rng.choice(pool)
                if t not in gold:
                    return t

        swap = rng.choice(near) if hard else distractor()
        extra = []
        if rng.random() < 0.25:
            x = distractor()
            if x != swap:
                extra.append(x)
        pair = [sorted(set(gold) - {drop} | {swap} | set(extra)), sorted(gold + extra)]
        splits[split].append(
            {"id": qid, "task": task, "gold": gold, "pair": pair, "hard": hard}
        )
    for name, rows in splits.items():
        rows.sort(key=lambda x: digest(x["id"]))
        print(name, len(rows), sum(r["hard"] for r in rows))
        (CACHE / (name + ".json")).write_text(json.dumps(rows))
        if name in ["test", "dev"]:
            safe = [
                r
                for r in rows
                if not re.search(
                    r"@|https?://|\d{7}|password|secret|token|api.key",
                    " ".join([r["task"]] + [docs[t] for p in r["pair"] for t in p]),
                    re.IGNORECASE,
                )
            ]
            (CACHE / (name + "-go.json")).write_text(
                json.dumps(safe[: 256 if name == "test" else 64])
            )
    (CACHE / "docs.json").write_text(json.dumps(docs))


def load(name):
    return json.loads((CACHE / (name + ".json")).read_text())


def examples(name):
    docs = load("docs")
    out = []
    for r in load(name):
        for y, panel in enumerate(r["pair"]):
            out.append(
                (
                    r["id"],
                    y,
                    {"task": r["task"], "skills": sorted(docs[t] for t in panel)},
                )
            )
    random.Random(422).shuffle(out)
    return out


if __name__ == "__main__":
    make()
