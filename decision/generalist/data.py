"""Panel-disjoint training, tuning and evaluation with two skill renderings."""

import json
import random
import re
from pathlib import Path

from decision.data import load

ROOT = Path(__file__).parent
WORK = Path("cache/generalist")
WORK.mkdir(exist_ok=True, parents=True)


def clean(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def plain(s):
    title, _, body = s.partition(" — ")
    op = title.partition(" / ")[2] or title
    op = re.sub("([a-z])([A-Z])", r"\1 \2", op).replace("_", " ").strip()
    if clean(body) in ("", "none", "null", "na", clean(op)):
        return op
    return op + ". " + body.strip()


def render(row, docs, mode):
    def label(t):
        return docs[t] if mode == "full" else plain(docs[t])

    return {
        "id": row["id"],
        "task": row["task"],
        "skills": [sorted(label(t) for t in p) for p in row["pair"]],
        "hard": row["hard"],
    }


def read(name):
    if name == "external":
        return [
            {
                "id": f"external-{i}",
                "task": q,
                "skills": [sorted([a, t]) for t in (c, b)],
            }
            for i, (q, a, b, c) in enumerate(
                json.loads((ROOT / "external.json").read_text())
            )
        ]
    if name == "challenges":
        return challenges()
    return json.loads((WORK / (name + ".json")).read_text())


def sample(rows, n, banned):
    result = []
    for r in rows:
        if r["id"] in banned or len(r["gold"]) < 2:
            continue
        x = render(r, docs, "plain")
        panels = x["skills"]
        if any(len(clean(s)) < 5 for p in panels for s in p) or set(
            map(clean, panels[0])
        ) == set(map(clean, panels[1])):
            continue
        if re.search(
            r"@|https?://|\d{7}|password|secret|token|api.key",
            " ".join([x["task"]] + [s for p in panels for s in p]),
            re.IGNORECASE,
        ):
            continue
        result.append(r)
        if len(result) == n:
            return result
    raise ValueError(len(result))


def keys(row):
    return {
        tuple(sorted(clean(label[t]) for t in panel))
        for panel in row["pair"] + [row["gold"]]
        for label in (full, short)
    }


def examples(name):
    data = [
        (r["id"], y, {"task": r["task"], "skills": s})
        for r in read(name)
        for y, s in enumerate(r["skills"])
    ]
    random.Random(31).shuffle(data)
    return data


if __name__ == "__main__":
    docs = load("docs")
    full = {t: clean(s) for t, s in docs.items()}
    short = {t: clean(plain(s)) for t, s in docs.items()}
    test = load("test")
    old = load("test-go")
    fresh = sample(test, 192, {x["id"] for x in old})
    confirm = sample(test, 160, {x["id"] for x in old + fresh})
    blocked = set().union(*(keys(x) for x in test))
    dev = [x for x in load("dev") if not keys(x) & blocked][:1100]
    blocked.update(k for x in dev for k in keys(x))
    train = [x for x in load("ref") + load("train") if not keys(x) & blocked]
    random.Random(15).shuffle(train)
    for name, rows, mode in [
        ("train", train, "full"),
        ("adapt", train, "plain"),
        ("valid", dev[:512], "full"),
        ("valid-plain", dev[512:], "plain"),
        ("shared", old, "full"),
        ("blind", fresh, "plain"),
        ("confirm", confirm, "plain"),
        ("test", test, "full"),
    ]:
        out = [render(x, docs, mode) for x in rows]
        print(name, len(out), sum(x["hard"] for x in rows))
        (WORK / (name + ".json")).write_text(json.dumps(out))


def challenges():
    import csv

    with (ROOT / "challenges.tsv").open() as f:
        return [
            {
                "id": f"case-{i}",
                "task": r["task"],
                "skills": [
                    sorted([r["shared"], r[k]]) for k in ("substitute", "required")
                ],
            }
            for i, r in enumerate(csv.DictReader(f, delimiter="\t"))
        ]
