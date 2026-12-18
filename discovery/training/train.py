"""Train evidence models and an intervention-reward contextual bandit."""

from pathlib import Path
import argparse
import csv
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from discovery.inference.engine import RUNS, coverage
from discovery.inference.policy import core, route

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / "cache/qa"
TASKS = ["Hotpot", "2Wiki", "MuSiQue"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Evidence(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.first = nn.Linear(len(mu), 64)
        self.second = nn.Linear(128, 48)
        self.last = nn.Linear(48, 1)

    def forward(self, x):
        h = self.first((x - self.mu) / self.sd).relu()
        z = torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1)
        return self.last(self.second(z).relu()).squeeze(-1).clamp(-12, 12)


def load(name):
    d = np.load(CACHE / (name + ".npz"))
    x, states, gold = d["x"][:1400], d["states"][:1400], d["gold"][:1400]
    c = core(states)
    clean = states[:, RUNS[:, 0]]
    success = (c & gold[:, None]) == gold[:, None]
    nominal = (clean & gold[:, None]) == gold[:, None]

    def tensor(z):
        return torch.as_tensor(z, dtype=torch.float32, device=DEVICE)

    return dict(
        x=tensor(x),
        target=tensor(coverage(gold, x.shape[1])),
        c=tensor(coverage(c, x.shape[1])),
        reward=tensor(success + 0.1 * nominal),
        states=states,
        success=success,
        nominal=nominal,
    )


def distribution(logits, c):
    w = (c * logits.exp()[:, None]).topk(4).values
    a, b, d, e = w.unbind(-1)
    mass = (
        a * b
        + a * d
        + a * e
        + b * d
        + b * e
        + d * e
        + a * b * d
        + a * b * e
        + a * d * e
        + b * d * e
        + a * b * d * e
    )
    # All actions can be impossible. The equal-logit case then has zero policy gradient.
    return F.log_softmax(torch.log(mass + 1e-9), dim=1)


def bandit(logits, c, reward):
    logp = distribution(logits, c)
    draws = torch.multinomial(logp.exp(), 8, replacement=True)
    r = reward.gather(1, draws)
    advantage = (r - r.mean(1, keepdim=True)) * 8 / 7
    return -(logp.gather(1, draws) * advantage).mean()


@torch.no_grad()
def validation(model, corpora):
    out = []
    for d in corpora:
        logits = model(d["x"][1100:]).cpu().numpy()
        i = route(logits, d["states"][1100:])
        out.append([d[k][np.arange(1100, 1400), i].mean() for k in ("success", "nominal")])
    return tuple(np.mean(out, 0))


def fit(corpora, seed, folder, writer):
    torch.manual_seed(seed)
    blocks = torch.cat([d["x"][:1100].reshape(-1, 28) for d in corpora])
    net = Evidence(blocks.mean(0), blocks.std(0).clamp_min(0.001)).to(DEVICE)
    init = copy.deepcopy(net.state_dict())
    for variant, epochs, lr in [
        ("supervised", 36, 0.002),
        ("hybrid", 16, 0.0004),
        ("reinforce", 36, 0.002),
    ]:
        if variant == "reinforce":
            net.load_state_dict(init)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        best = (-1, -1)
        for ep in range(epochs):
            order = torch.randperm(1100, device=DEVICE)
            for ids in order.split(128):
                opt.zero_grad()
                losses = []
                for d in corpora:
                    logits = net(d["x"][ids])
                    bce = F.binary_cross_entropy_with_logits(logits, d["target"][ids])
                    if variant == "supervised":
                        loss = bce
                    else:
                        loss = bandit(logits, d["c"][ids], d["reward"][ids])
                        if variant == "hybrid":
                            loss = loss + 0.25 * bce
                    losses.append(loss)
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 2:
                continue
            val = validation(net, corpora)
            writer.writerow([seed, variant, ep + 1, *val])
            if val > best:
                snapshot = copy.deepcopy(net.state_dict())
                best = val
        net.load_state_dict(snapshot)
        np.savez(
            folder / f"{variant}-{seed}.npz", **{k: v.cpu().numpy() for k, v in snapshot.items()}
        )
        print(seed, variant, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--exclude", choices=TASKS)
    args = parser.parse_args()
    folder = CACHE / "pilot" if args.pilot else ROOT / "model"
    if args.exclude:
        folder = folder / ("without-" + args.exclude)
    folder.mkdir(exist_ok=True, parents=True)
    data = [load(k) for k in TASKS if k != args.exclude]
    print("Training on", DEVICE, torch.__version__)
    torch.set_num_threads(3)
    with (folder / "validation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "method", "epoch", "robust", "clean"])
        for seed in [17] if args.pilot or args.exclude else [17, 41, 83]:
            fit(data, seed, folder, writer)
    if DEVICE == "cuda":
        print("Peak allocated MB", torch.cuda.max_memory_allocated() / 1e6)
