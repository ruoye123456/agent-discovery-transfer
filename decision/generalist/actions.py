"""Action contrast curriculum with independent objects and counterfactual verbs."""

import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from decision.generalist.data import WORK
from decision.generalist.inputs import Inputs
from decision.generalist.train import batches, forward, predict

OBJECTS = [
    "poll",
    "pipeline",
    "mailing list",
    "project",
    "page",
    "post",
    "spreadsheet",
    "board",
    "channel",
    "rule",
    "filter",
    "macro",
    "ticket",
    "diagram",
    "payment request",
    "expense claim",
    "questionnaire",
    "journal entry",
    "contract template",
    "contact",
    "expense report",
    "user group",
    "collection",
    "alert",
    "playlist",
    "database table",
    "chart",
    "canvas",
    "message",
    "product listing",
    "dashboard",
    "profile",
    "image",
    "job",
    "workflow",
    "notification",
    "drawing",
    "comment",
    "resource",
    "audience",
    "task",
    "entry",
    "notebook",
    "article",
    "form",
    "price list",
    "team",
    "audio clip",
    "course",
    "draft",
    "bookmark",
]
ACTIONS = [
    ("create", "make a new", "add"),
    ("delete", "remove", "erase"),
    ("rename", "change the name of", "retitle"),
    ("read", "view", "fetch"),
    ("copy", "duplicate", "clone"),
    ("publish", "make public", "release"),
    ("share", "grant access to", "share"),
    ("edit", "modify", "update"),
    ("archive", "move to the archive", "archive"),
    ("lock", "freeze", "lock"),
    ("unlock", "unfreeze", "unlock"),
    ("enable", "turn on", "activate"),
    ("disable", "turn off", "deactivate"),
    ("approve", "accept", "approve"),
    ("reject", "decline", "reject"),
    ("schedule", "set a time for", "schedule"),
    ("cancel", "call off", "cancel"),
    ("download", "save a local copy of", "download"),
    ("upload", "transfer to the server", "upload"),
    ("search for", "look up", "find"),
    ("print", "get a paper copy of", "print"),
    ("restore", "recover", "restore"),
    ("translate", "translate", "translate"),
    ("summarize", "summarize", "summarize"),
]


def action_pairs(enc, n):
    rng = random.Random(177)
    arr = np.zeros((n, 2, 224), dtype=np.int32)
    for i in range(n):
        a, b, c = rng.sample(ACTIONS, 3)
        obj, other = rng.sample(OBJECTS, 2)
        if rng.random() < 0.35:
            other = obj

        def phrase(action, noun):
            return rng.choice(action) + " " + rng.choice(["my ", "the ", ""]) + noun

        def skill(action, noun):
            return (
                rng.choice(["Can ", "Supports: ", "", "Ability to "])
                + rng.choice([action[0], action[2]])
                + " "
                + noun
            )

        parts = [phrase(a, obj), phrase(b, other)]
        rng.shuffle(parts)
        q = (
            rng.choice(["Please ", "I need to ", "", "Could you "])
            + rng.choice([" and then ", " and ", ". Also, "]).join(parts)
            + "."
        )
        shared = skill(a, obj)
        if rng.random() < 0.35:
            neg = "Check whether you can " + c[0] + " " + other
            if rng.random() < 0.5:
                neg = "Read the history of the " + b[0] + " operation for " + other
        else:
            neg = skill(c, other)
        for y, s in enumerate([neg, skill(b, other)]):
            ids = enc.one(q, [shared, s])
            arr[i, y, : len(ids)] = ids
    return arr


def run(name):
    torch.manual_seed(89)
    np.random.seed(89)
    random.seed(89)
    mini = name == "joint"
    base = "mini" if mini else "modern"
    enc = Inputs("cache/" + base)
    net = AutoModelForSequenceClassification.from_pretrained(
        WORK / name, attn_implementation="sdpa"
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, fused=True)

    def data(key):
        return np.load(WORK / (base + "-" + key + ".npy"))

    samples = action_pairs(enc, 6200)
    dev = np.concatenate([data("valid"), data("valid-plain"), samples[-200:]])
    mix = np.concatenate(
        [data("train")[:6000], data("adapt")[6000:12000], samples[:-200]]
    )
    best = 0
    for step, (_, x) in enumerate(batches(mix, 48 if mini else 32, True), 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            neg, pos = forward(net, x, mini).reshape(-1, 2).unbind(1)
            loss = (
                F.softplus(neg) + F.softplus(-pos) + 0.5 * F.softplus(neg - pos)
            ).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 150 == 0 or step == (375 if mini else 563):
            scores = predict(net, dev, mini)
            t = max(
                np.arange(-1.5, 1.51, 0.05),
                key=lambda v: (((scores >= v) == [0, 1]).mean(), -abs(v)),
            )
            hit = (scores >= t) == [0, 1]
            print(step, t, hit.mean(), hit[:1100].mean(), hit[1100:].mean(), flush=True)
            if hit.mean() > best:
                best = hit.mean()
                directory = WORK / (name + "-actions")
                net.save_pretrained(directory)
                np.savez(
                    directory / "selection.npz", threshold=t, step=step, scores=scores
                )


if __name__ == "__main__":
    run(sys.argv[1])
