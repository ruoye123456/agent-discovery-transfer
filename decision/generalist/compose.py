"""Mix disjoint-sector compositional data with labeled task pairs."""

import json
import math
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from decision.generalist.data import ROOT, WORK
from decision.generalist.inputs import Inputs
from decision.generalist.train import batches, forward, predict


def compose(enc, groups, n, seed):
    rng = random.Random(seed)
    examples = np.zeros((n, 2, 224), dtype=np.int32)
    for i in range(n):
        size = rng.choices([1, 2, 3, 4], [0.08, 0.65, 0.22, 0.05])[0]
        block = rng.choice(groups)
        ops = (
            rng.sample(block, size)
            if rng.random() < 0.75
            else [rng.choice(g) for g in rng.sample(groups, size)]
        )
        chosen = rng.randrange(size)
        commands = [op[0].rstrip(" .?!") for op in ops]
        first = rng.choice(["", "Please ", "I need to ", "Could you ", "Help me "])
        q = (
            first
            + rng.choice([" and then ", ". Also, ", " and ", ", then ", "; "]).join(
                commands
            )
            + "."
        )
        q = q[0].upper() + q[1:]
        pos = [o[1] for o in ops]
        if rng.random() < 0.18:
            pos.append(rng.choice(rng.choice(groups))[1])
        neg = pos.copy()
        if rng.random() < 0.6:
            neg[chosen] = ops[chosen][2]
        else:
            candidates = [
                c[1] for c in rng.choice([block, rng.choice(groups)]) if c[1] not in pos
            ]
            neg[chosen] = rng.choice(candidates)
        terminal = rng.choice([".", ""])
        for y, panel in enumerate([neg, pos]):
            s = [s[0].upper() + s[1:].rstrip(" .") + terminal for s in panel]
            ids = enc.one(q, s)
            examples[i, y, : len(ids)] = ids
    return examples


def train(name):
    seed = 91
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    mini = name == "joint"
    base = "mini" if mini else "modern"
    model = AutoModelForSequenceClassification.from_pretrained(
        WORK / (name + "-actions"), attn_implementation="sdpa"
    ).cuda()
    enc = Inputs("cache/" + base)
    groups = list(json.loads((ROOT / "atoms.json").read_text()).values())
    held = compose(enc, groups[-5:], 400, 92)
    synth = compose(enc, groups[:-5], 6000, 91)

    def load(k):
        return np.load(WORK / (base + "-" + k + ".npy"))

    dev = np.concatenate([load("valid"), load("valid-plain"), held])
    mix = np.concatenate(
        [load("train")[12000:16500], load("adapt")[16500:21000], synth]
    )
    bs = 48 if mini else 32
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    best = 0
    total = math.ceil(len(mix) / bs)
    for step, (_, x) in enumerate(batches(mix, bs, True), 1):
        model.train()
        opt.param_groups[0]["lr"] = 1.5e-5 * min(1, step / 30, 1.2 - step / total)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            neg, pos = forward(model, x, mini).reshape(-1, 2).unbind(1)
            loss = (
                F.softplus(neg) + F.softplus(-pos) + 0.5 * F.softplus(neg - pos)
            ).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 150 == 0 or step == total:
            scores = predict(model, dev, mini)
            cut = max(
                np.arange(-2.0, 2.01, 0.05),
                key=lambda v: (((scores >= v) == [0, 1]).mean(), -abs(v)),
            )
            hit = (scores >= cut) == [0, 1]
            print(
                step, cut, hit.mean(), hit[:1100].mean(), hit[1100:].mean(), flush=True
            )
            if hit.mean() > best:
                best = hit.mean()
                target = WORK / (name + "-final")
                model.save_pretrained(target)
                np.savez(
                    target / "selection.npz", threshold=cut, step=step, scores=scores
                )


if __name__ == "__main__":
    train(sys.argv[1])
