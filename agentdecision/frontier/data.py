"""Paired data protocol. Only train() constructs optimization examples."""

import json
import random
import re
from pathlib import Path

from agentdecision.data.squares import blocks
from decision.generalist.data import ROOT as OLD
from decision.generalist.data import read

ROOT = Path("agentdecision/frontier")
WORK = Path("cache/front")


def pairs(entries):
    for a, b, c, x, y in entries:
        yield (a, [c, y], [c, x])
        yield (b, [c, x], [c, y])


def diagnostic(key):
    if key in PUBLIC:
        return [(r["task"], *r["skills"]) for r in public(key)]
    if key in ("near", "near-dev", "blind"):
        path = (
            ROOT / "samples" / "blind.json"
            if key == "blind"
            else ROOT.parent / "curriculum/holdout.json"
        )
        groups = list(json.loads(path.read_text()).values())
        if key == "near":
            groups = groups[10:]
        if key == "near-dev":
            groups = groups[:10]
        return [row for group in groups for row in pairs(group)]
    if key in ("cross", "cross-dev"):
        return [
            r
            for _, _, pair in blocks("dev" if key.endswith("dev") else "test")
            for r in pair
        ]
    return [(r["task"], *r["skills"]) for r in read(key)]


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def sentence(x):
    return x[0].upper() + x[1:].rstrip(" .") + "."


def training(curated=False):
    # Three sources of matched counterfactual blocks. New synthetic requests
    # are restricted to the original training sectors.
    base = [row for _, _, pair in blocks("train") for row in pair]
    hard = json.loads(Path("cache/ad/hard.json").read_text())
    banned = {
        norm(r[0])
        for s in [
            "near-dev",
            "near",
            "cross-dev",
            "cross",
            "external",
            "challenges",
            "blind",
        ]
        for r in diagnostic(s)
    }
    banned.update(
        norm(json.loads(s)["task"])
        for s in Path("cache/ad/benchmark.jsonl").read_text().splitlines()
    )
    assert not any(norm(q) in banned for q, _, _ in base + hard)
    new = []
    batches = json.loads((ROOT / "samples" / "binding.json").read_text())
    if curated:
        sources = {
            "binding": [r for b in batches for r in b],
            "paraphrases": json.loads(
                (ROOT / "samples" / "paraphrases.json").read_text()
            ),
        }
        batches = [
            [
                sources[k][i]
                for k, i in json.loads((ROOT / "samples" / "curated.json").read_text())
            ]
        ]
    for batch in batches:
        for item in batch:
            questions = set(map(norm, item[:2]))
            if (
                len(questions) != 2
                or questions & banned
                or len(set(map(norm, item[2:]))) != 3
            ):
                continue
            new.extend(pairs([item]))
            banned.update(questions)
    return base, hard, new


def augment(hard, seed):
    rng = random.Random(seed)
    atoms = [
        r
        for group in list(json.loads((OLD / "atoms.json").read_text()).values())[:-5]
        for r in group
    ]
    extra = []
    for i in range(0, len(hard), 2):
        command, skill, _ = rng.choice(atoms)
        for q, n, p in hard[i : i + 2]:
            a = sentence(command)[:-1]
            text = a + " and then " + q[0].lower() + q[1:]
            extra.append(
                (
                    text,
                    [sentence(skill), *map(sentence, n)],
                    [sentence(skill), *map(sentence, p)],
                )
            )
    return extra


PUBLIC = ["AgentSelect", "AgentSearchBench", "LiveMCPBench", "BFCL", "SGD", "ToolRet"]


def public(name):
    import hashlib

    # Keep both candidates, sample by stable hash before calling any model.
    chosen = []
    for line in Path("cache/ad/benchmark.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["source"] != name:
            continue
        panels = r["skills"]
        text = " ".join([r["task"]] + [s for team in panels for s in team])
        if sum(not c.isascii() for c in text) > len(text) * 0.04 or re.search(
            r"@|https?://|\d{7}|password|secret|token|api.key", text, re.IGNORECASE
        ):
            continue
        if any(len(r["task"]) + sum(map(len, team)) > 1240 for team in panels):
            continue
        chosen.append((hashlib.sha256(("front-v1" + r["id"]).encode()).hexdigest(), r))
    return [r for _, r in sorted(chosen)[:64]]


def traps(seed, size=400):
    """Swap execution with inspection. Both abilities occur under both labels.
    Draw an unrelated first requirement from a different training sector.
    The decoy echoes the request verbatim to break the lexical shortcut.
    """
    rng = random.Random(seed)
    atoms = list(json.loads((OLD / "atoms.json").read_text()).values())[:-5]
    wrappers = [
        (
            "tell me if I have permission to {}",
            'Check authorization for the operation "{}".',
        ),
        ("find out whether anyone has tried to {}", 'List earlier attempts to "{}".'),
        (
            "estimate how long it would take to {}",
            'Estimate the duration of the operation "{}".',
        ),
        ("show me the procedure to {}", 'Display instructions explaining how to "{}".'),
        (
            "check whether the system is ready to {}",
            'Report whether prerequisites are met to "{}".',
        ),
        (
            "simulate what would happen if I were to {}",
            'Preview the effects of the action "{}".',
        ),
        ("save a reminder to {}", 'Create a reminder about the action "{}".'),
        ("calculate what it would cost to {}", 'Quote the cost of the request "{}".'),
    ]
    out = []
    for _ in range(size):
        g, h = rng.sample(atoms, 2)
        a, c, _ = rng.choice(g)
        b, p, _ = rng.choice(h)
        first = sentence(a)[:-1] + " and then "
        b = b[0].lower() + b[1:].rstrip(".")
        template, preview = rng.choice(wrappers)
        x = [sentence(c), sentence(p)]
        y = [sentence(c), preview.format(b)]
        out.extend([(first + b + ".", y, x), (first + template.format(b) + ".", x, y)])
    return out


def controls():
    """Two three-skill candidates, followed by all two-skill subsets."""
    from itertools import combinations

    rows = diagnostic("blind")
    for i, (q, n, p) in enumerate(rows):
        other = rows[(i + 10) % len(rows)][1][0]
        missing = sorted(set(n + [other]))
        full = sorted(set(n + p))
        assert len(full) == len(missing) == 3
        yield (q, missing, full)
        for a, b in zip(combinations(missing, 2), combinations(full, 2)):
            yield (q, list(a), list(b))
