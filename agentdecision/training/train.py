"""Compare identical training batches with and without the interaction objective."""

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from agentdecision.data.squares import blocks
from agentdecision.training.adapters import attach
from decision.generalist.compose import compose
from decision.generalist.data import ROOT, WORK
from decision.generalist.inputs import Inputs
from decision.generalist.train import batches, forward, predict

BASE = Path("dist/generalist/modern-final")
OUT = Path("cache/ad")


def encode(enc, split):
    if split == "hard":
        rows = json.loads((OUT / "hard.json").read_text())
    elif split.startswith("sgd"):
        rows = [
            (r["task"], *r["skills"])
            for r in map(json.loads, (OUT / f"{split}.jsonl").read_text().splitlines())
        ]
    else:
        rows = [row for _, _, pair in blocks(split) for row in pair]
    arr = np.zeros((len(rows), 2, 224), dtype=np.int32)
    for i, (q, n, p) in enumerate(rows):
        for y, panel in enumerate([n, p]):
            tokens = enc.one(q, panel)
            arr[i, y, : len(tokens)] = tokens
    return arr


def train(mode):
    assert mode in (
        "bce",
        "square",
        "mixed-bce",
        "mixed-square",
        "lora-square",
        "lora-bce",
    )
    adapter = mode.startswith("lora")
    mixed = adapter or mode.startswith("mixed")
    random.seed(125)
    torch.manual_seed(125)
    np.random.seed(125)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.model.embeddings.requires_grad_(False)
    model.model.layers[:-3].requires_grad_(False)
    if adapter:
        attach(model)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    print(sum(p.numel() for p in params.values()))
    opt = torch.optim.AdamW(params.values(), lr=3e-5, fused=True)
    enc = Inputs(BASE)

    def load(split):
        return np.load(WORK / f"modern-{split}.npy")

    squares = encode(enc, "train").reshape(-1, 4, 224)
    groups = list(json.loads((ROOT / "atoms.json").read_text()).values())
    dev = np.concatenate(
        [
            encode(enc, "dev"),
            load("valid"),
            load("valid-plain"),
            compose(enc, groups[-5:], 400, 92),
        ]
    )
    bounds = [len(encode(enc, "dev")), len(dev) - 400]
    if mixed:
        squares = np.concatenate([squares, encode(enc, "hard").reshape(-1, 4, 224)])
        dialogs = encode(enc, "sgd-train").reshape(-1, 4, 224)
        bounds.append(len(dev))
        dev = np.concatenate([dev, encode(enc, "sgd-dev")])
    train, plain = load("train"), load("adapt")
    best = -1
    epochs, bs, peak = (4, 24, 1.5e-4) if adapter else (6, 16, 3e-5)
    for epoch in range(epochs):
        i = epoch * 1000
        replay = np.concatenate(
            [
                train[i : i + 500],
                plain[i + 500 : i + 1000],
                compose(enc, groups[:-5], 600, 251 + epoch),
            ]
        ).reshape(-1, 4, 224)
        arr = np.concatenate([squares, replay, dialogs] if mixed else [squares, replay])
        for j, (indices, x) in enumerate(batches(arr, bs, True)):
            t = (epoch + j / math.ceil(len(arr) / bs)) / epochs
            opt.param_groups[0]["lr"] = peak * min(1, 0.1 + 12 * t, 1.12 - t)
            opt.zero_grad(set_to_none=True)
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = forward(model, x, False).view(-1, 2, 2)
                y = torch.tensor([0.0, 1.0], device="cuda").expand_as(z)
                loss = F.binary_cross_entropy_with_logits(z, y)
                if mode.endswith("square"):
                    mask = torch.as_tensor(indices < len(squares), device="cuda")
                    margin = (z[:, :, 1] - z[:, :, 0]).mean(1)
                    loss = (
                        loss
                        + 0.5 * (z.sigmoid() - y).square().mean()
                        + 0.3 * (mask * F.softplus(-margin)).mean()
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
        scores = predict(model, dev, False)

        def quality(t, scores=scores):
            hit = (scores >= t) == [0, 1]
            return np.array([a.mean() for a in np.split(hit, bounds)])

        threshold = max(
            np.arange(-2, 2.01, 0.1), key=lambda t: (quality(t).mean(), -abs(t))
        )
        metrics = quality(threshold)
        print(epoch + 1, threshold, metrics, metrics.mean(), flush=True)
        if metrics.mean() > best:
            best = metrics.mean()
            save_file(
                {k: v.detach().cpu().half() for k, v in params.items()},
                OUT / f"{mode}.safetensors",
            )
            np.savez(
                OUT / f"{mode}.npz", epoch=epoch + 1, threshold=threshold, scores=scores
            )


if __name__ == "__main__":
    train(sys.argv[1])
