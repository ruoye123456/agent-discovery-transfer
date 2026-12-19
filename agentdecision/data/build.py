"""Construct matched Yes/No pairs. Only task and one panel enter a model."""

import ast
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from agentdecision.data.fetch import BFCL, DATA, DOMAINS
from agentdecision.data.squares import blocks
from decision.generalist.data import read

OUT = Path("agentdecision/results")


def norm(x):
    return " ".join(re.findall(r"\w+", x.casefold()))


def hashtext(s):
    return hashlib.sha256(s.encode()).hexdigest()


def parquet(name):
    return pq.read_table(DATA / (name + ".parquet")).to_pylist()


def linefile(name):
    with (DATA / (name + ".json")).open() as f:
        for line in f:
            yield json.loads(line)


def record(source, key, q, neg, pos, group=None):
    return {
        "source": source,
        "id": str(key),
        "group": str(group or key),
        "task": q.strip(),
        "skills": [sorted(s.strip()[:1200] for s in panel) for panel in (neg, pos)],
    }


def replace(source, key, q, docs, gold, pool=None, group=None):
    gold = sorted(set(gold))
    if not gold or not set(gold) <= docs.keys():
        return
    removed = min(gold, key=lambda k: hashtext(str(key) + str(k)))
    rest = set(gold) - {removed}
    choices = set(docs if pool is None else pool) - set(gold)
    valid = {norm(docs[k]) for k in gold}
    choices = [k for k in choices if norm(docs[k]) not in valid]
    if not choices:
        return

    def ranking(k):
        a, b = (set(norm(s).split()) for s in (docs[k], docs[removed]))
        return len(a & b) / max(1, len(a | b)), hashtext(str(key) + str(k))

    alt = max(choices, key=ranking)
    yield record(
        source, key, q, [docs[k] for k in rest | {alt}], [docs[k] for k in gold], group
    )


def search():
    agents = {
        a["agent_id"]: a["agent_description"]
        for a in parquet("agents")
        if a["agent_description"]
    }
    for t in parquet("single-agent_task_query"):
        labels = ast.literal_eval(t["ranking_labels"])
        options = [
            [k for k, v in labels.items() if v == y and k in agents] for y in (0, 1)
        ]
        if all(options):
            n, p = [min(keys, key=lambda k: hashtext(t["id"] + k)) for keys in options]
            yield record(
                "AgentSearchBench", t["id"], t["task"], [agents[n]], [agents[p]]
            )


def live():
    tools = defaultdict(list)
    for server in json.loads((DATA / "tools.json").read_text()):
        for key, spec in server["tools"].items():
            for t in spec["tools"]:
                tools[t["name"]].append((key, t.get("description") or ""))
    docs = {k: k + " " + v[0][1] for k, v in tools.items() if len(v) == 1}
    for r in json.loads((DATA / "all_annotations.json").read_text()):
        names = [
            s.strip()
            for s in re.findall(
                r"^\s*\d+[.、)]\s*(.+)", r["Annotator Metadata"]["Tools"], re.MULTILINE
            )
        ]
        if not names or not set(names) <= docs.keys():
            continue
        removed = min(sorted(set(names)), key=lambda k: hashtext(str(r["task_id"]) + k))
        pool = {k for k in docs if tools[k][0][0] == tools[removed][0][0]} - set(names)
        yield from replace(
            "LiveMCPBench", r["task_id"], r["Question"], docs, names, pool or None
        )


def bfcl():
    for part in BFCL:
        answers = {
            r["id"]: r["ground_truth"] for r in linefile("possible_answer" + part)
        }
        for r in linefile(part):
            turns = r["question"]
            if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0]["role"] != "user":
                continue
            docs = {
                t["name"]: t["name"] + " " + (t.get("description") or "")
                for t in r["function"]
            }
            calls = [name for call in answers[r["id"]] for name in call]
            yield from replace("BFCL", r["id"], turns[0][0]["content"], docs, calls)


def toolret():
    corpus = {r["id"]: r["text"] for r in parquet("apibank-corpus")}
    for domain in DOMAINS:
        gold = defaultdict(list)
        for r in parquet(domain + "-qrels"):
            if r["score"] > 0:
                gold[r["query-id"]].append(r["corpus-id"])
        tools = {k: json.loads(corpus[k]) for row in gold.values() for k in row}
        docs = {k: str(t["name"]) + " " + t["description"] for k, t in tools.items()}
        for r in parquet(domain + "-queries"):
            yield from replace(
                "ToolRet",
                domain + ":" + str(r["id"]),
                r["text"],
                docs,
                gold[r["id"]],
                group=domain,
            )


def sgd(split="test"):
    with zipfile.ZipFile(DATA / "sgd.zip") as z:
        base = z.namelist()[0] + split + "/"
        services = {
            s["service_name"]: {a["name"]: a["description"] for a in s["intents"]}
            for s in json.loads(z.read(base + "schema.json"))
        }
        for fn in sorted(z.namelist()):
            if not fn.startswith(base + "dialogues_") or not fn.endswith(".json"):
                continue
            for r in json.loads(z.read(fn)):
                turn = r["turns"][0]
                if turn["speaker"] != "USER" or len(turn["frames"]) != 1:
                    continue
                f = turn["frames"][0]
                intent = f["state"]["active_intent"]
                if not any(
                    a["act"] == "INFORM_INTENT" and intent in a["values"]
                    for a in f["actions"]
                ):
                    continue
                yield from replace(
                    "SGD",
                    r["dialogue_id"],
                    turn["utterance"],
                    services[f["service"]],
                    [intent],
                    group=f["service"],
                )


def candidates():
    for r in read("test"):
        yield record("AgentSelect", r["id"], r["task"], *r["skills"])
    yield from search()
    yield from live()
    yield from bfcl()
    yield from toolret()
    yield from sgd()
    for sector, key, pair in blocks("test"):
        for i, row in enumerate(pair):
            yield record("CrossAction", key + str(i), *row, group=sector)


def build():
    seen = {
        norm(r["task"])
        for split in ["train", "valid", "valid-plain", "external", "challenges"]
        for r in read(split)
    }
    seen.update(
        norm(q)
        for split in ("train", "dev")
        for _, _, pair in blocks(split)
        for q, _, _ in pair
    )
    count = Counter()
    rejects = Counter()
    OUT.mkdir(parents=True, exist_ok=True)
    with (
        (DATA / "benchmark.jsonl").open("w") as out,
        (DATA / "index.csv").open("w") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "id", "group", "skills", "sha256"])
        for r in candidates():
            q = norm(r["task"])
            n, p = [set(map(norm, panel)) for panel in r["skills"]]
            if (
                len(r["task"]) > 2400
                or not q
                or q in seen
                or "" in n | p
                or n == p
                or len(n) != len(p)
                or len(p) > 32
                or len(p) != len(r["skills"][1])
                or len(n) != len(r["skills"][0])
            ):
                rejects[r["source"]] += 1
                continue
            seen.add(q)
            s = json.dumps(r, sort_keys=True, ensure_ascii=False)
            out.write(s + "\n")
            w.writerow([r["source"], r["id"], r["group"], len(n), hashtext(s)])
            count[r["source"]] += 1
    assert count["CrossAction"] == 2 * len(list(blocks("test")))
    if (DATA / "index.csv").read_bytes() != (OUT / "index.csv").read_bytes():
        raise ValueError("Reconstructed pairs differ from the frozen manifest")
    print(count, rejects)


if __name__ == "__main__":
    build()
