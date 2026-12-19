"""Continue the released LoRA on matched budgets with uniform or tagged replay."""

import json
import random
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from agentdecision.curriculum.tag import ROOT, TAGS, items
from agentdecision.training.train import (
    BASE,
    OUT,
    WORK,
    Inputs,
    attach,
    batches,
    encode,
    forward,
    predict,
)


def holdout(enc, split):
    sectors = list(json.loads((ROOT / "holdout.json").read_text()).values())
    groups = sectors[:10] if split == "dev" else sectors[10:]
    rows = []
    for group in groups:
        for a, b, c, x, y in group:
            rows.extend([(a, [c, y], [c, x]), (b, [c, x], [c, y])])
    out = np.zeros((len(rows), 2, 224), dtype=np.int32)
    for i, (q, n, p) in enumerate(rows):
        for j, s in enumerate([n, p]):
            ids = enc.one(q, s)
            out[i, j, : len(ids)] = ids
    return out


def strata():
    tags = {r["key"]: r for r in map(json.loads, TAGS.read_text().splitlines())}
    flags = np.array(
        [[tags[k][j] for j in ("scope", "state", "conflict")] for k, _ in items()]
    )
    print("flags", flags.sum(0))
    return flags / flags.sum(0)


def run(name):
    assert name in ["lora-tagged", "lora-uniform", "lora-robust"]
    rng = np.random.default_rng(312)
    torch.manual_seed(312)
    random.seed(312)
    np.random.seed(312)
    weights = np.zeros(3)
    if name != "lora-uniform":
        groups = strata()
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    attach(model)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    init = load_file("agentdecision/model/update.safetensors")
    assert params.keys() == init.keys()
    model.load_state_dict(init, strict=False)
    opt = torch.optim.AdamW(params.values(), lr=6e-5, fused=True)
    enc = Inputs(BASE)

    def load(s):
        return np.load(WORK / f"modern-{s}.npy")

    clean = encode(enc, "train").reshape(-1, 4, 224)
    hard = encode(enc, "hard").reshape(-1, 4, 224)
    dialogs = encode(enc, "sgd-train").reshape(-1, 4, 224)
    replay = load("adapt")[8000:12000].reshape(-1, 4, 224)
    parts = [
        holdout(enc, "dev"),
        encode(enc, "dev"),
        load("valid-plain"),
        encode(enc, "sgd-dev")[:400],
    ]
    dev = np.concatenate(parts)
    best = -1
    for epoch in range(4):
        prob = np.full(len(hard), 1 / len(hard))
        if name != "lora-uniform":
            mixture = np.exp(weights - weights.max())
            mixture /= mixture.sum()
            print("mixture", mixture)
            prob = 0.5 * prob + 0.5 * groups @ mixture
        idx = rng.choice(len(hard), 500, replace=True, p=prob)
        arr = np.concatenate(
            [
                hard,
                hard[idx],
                clean[rng.choice(len(clean), 250, replace=False)],
                dialogs[rng.choice(len(dialogs), 150, replace=False)],
                replay[rng.choice(len(replay), 300, replace=False)],
            ]
        )
        for indices, x in batches(arr, 25, True):
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = forward(model, x, False).view(-1, 2, 2)
                y = torch.tensor([0.0, 1.0], device="cuda").expand_as(z)
                margin = (z[:, :, 1] - z[:, :, 0]).mean(1)
                mask = torch.as_tensor(indices < 1250, device="cuda")
                loss = (
                    F.binary_cross_entropy_with_logits(z, y)
                    + 0.5 * (z.sigmoid() - y).square().mean()
                    + 0.3 * (mask * F.softplus(-margin)).mean()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
        if name == "lora-robust":
            # Exponential weights on per-stratum supervised risk, training data only.
            logits = predict(model, hard.reshape(-1, 2, 224), False)
            risk = np.logaddexp(0, logits * [1, -1]).reshape(-1, 4).mean(1)
            weights += 6 * (risk @ groups)
        scores = predict(model, dev, False)

        def quality(t, scores=scores):
            h = (scores >= t) == [0, 1]
            return np.array(
                [
                    part.mean()
                    for part in np.split(h, np.cumsum(list(map(len, parts)))[:-1])
                ]
            )

        t = max(np.arange(-15, 16) / 10, key=lambda v: (quality(v).mean(), -abs(v)))
        print(epoch + 1, t, quality(t), quality(t).mean(), flush=True)
        if quality(t).mean() > best:
            best = quality(t).mean()
            save_file(
                {k: v.detach().cpu().half() for k, v in params.items()},
                OUT / f"{name}.safetensors",
            )
            np.savez(OUT / f"{name}.npz", epoch=epoch + 1, threshold=t, scores=scores)


if __name__ == "__main__":
    run(sys.argv[1])
