"""Fit a paired binary classifier. Export portable NumPy weights."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CACHE = Path("cache/decision")
MODEL = Path(__file__).parent / "model"


def fit(train, dev, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(train.shape[-1], 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 48),
        nn.ReLU(),
        nn.Linear(48, 1),
    ).to(train.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    best = float("inf")
    for epoch in range(32):
        net.train()
        for ids in torch.randperm(len(train), device=train.device).split(512):
            z = net(train[ids]).squeeze(-1)
            loss = (
                F.softplus(z[:, 0])
                + F.softplus(-z[:, 1])
                + 0.5 * F.softplus(z[:, 0] - z[:, 1])
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z = net(dev).squeeze(-1)
            loss = (F.softplus(z[:, 0]) + F.softplus(-z[:, 1])).mean().item()
            if loss < best:
                best = loss
                weights = [p.detach().cpu().numpy().copy() for p in net.parameters()]
                score = z.cpu().numpy().copy()
                chosen = epoch
    print(seed, chosen, best, ((score >= 0) == [0, 1]).mean(), flush=True)
    return weights, score


if __name__ == "__main__":
    import sys

    suffix = "-text" if "--text" in sys.argv else ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    print(device, flush=True)
    a, b = [np.load(CACHE / (s + suffix + ".npy")) for s in ("train", "dev")]
    mu = a.mean((0, 1))
    sd = a.std((0, 1)).clip(0.0001)
    train, dev = [
        torch.tensor(((v - mu) / sd).clip(-8, 8), device=device) for v in (a, b)
    ]
    results = [fit(train, dev, seed) for seed in (17, 41, 83)]
    z = np.mean([r[1] for r in results], 0)
    thresholds = np.arange(-2, 2.01, 0.025)
    threshold = max(thresholds, key=lambda t: (((z >= t) == [0, 1]).mean(), -abs(t)))
    print("dev", threshold, ((z >= threshold) == [0, 1]).mean())
    np.savez_compressed(
        MODEL / ("head" + suffix + ".npz"),
        mu=mu,
        sd=sd,
        threshold=threshold,
        **{f"p{i}": np.stack(v) for i, v in enumerate(zip(*(r[0] for r in results)))},
    )
