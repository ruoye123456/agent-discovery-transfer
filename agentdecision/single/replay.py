"""Continue the domain adapter with training-only real service descriptions."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from agentdecision.frontier.data import diagnostic, norm
from agentdecision.frontier.run import batches, encode
from decision.generalist.data import read

from .experiment import metrics, predict
from .latency import Single
from .teachers import CACHE, corpus


def splits(expand=False, scale=False):
    rng = random.Random(702)
    ad = Path("cache/ad")
    excluded = {
        norm(json.loads(line)["task"])
        for line in (ad / "benchmark.jsonl").read_text().splitlines()
    }
    for name in (
        "external",
        "challenges",
        "near",
        "cross",
        "blind",
        "near-dev",
        "cross-dev",
    ):
        excluded.update(norm(q) for q, _, _ in diagnostic(name))
    for name in ("shared", "blind", "confirm"):
        excluded.update(norm(r["task"]) for r in read(name))
    old = corpus()
    excluded.update(norm(q) for q, _, _ in old)

    def sample(rows, size):
        out = []
        for r in rows:
            key = norm(r["task"])
            if (
                key in excluded
                or "<|" in str(r)
                or sum(map(len, r["skills"][0] + r["skills"][1])) > 2200
            ):
                continue
            excluded.add(key)
            out.append((r["task"], *r["skills"]))
            if len(out) == size:
                return out
        raise ValueError((size, len(out)))

    def sgd(key):
        return list(
            map(json.loads, (ad / ("sgd-" + key + ".jsonl")).read_text().splitlines())
        )

    dev = [
        diagnostic("near-dev") + diagnostic("cross-dev"),
        sample(read("valid"), 200) + sample(read("valid-plain"), 200),
        sample(sgd("dev"), 240),
    ]
    train = [
        sample(read("train"), 1100),
        sample(read("adapt"), 1100),
        sample(sgd("train"), 1000),
    ]
    if expand:
        # New normalized task strings for both styles, preserving the original dev sets.
        train[:2] = [sample(read("train"), 4000), sample(read("adapt"), 4000)]
    if scale:
        train[:2] = [sample(read("train"), 12000), sample(read("adapt"), 12000)]
    blocks = 2500 if scale else 1500 if expand else 1200
    replay = [
        old[2 * i + j] for i in rng.sample(range(len(old) // 2), blocks) for j in (0, 1)
    ]
    return replay + [row for source in train for row in source], dev


def choose(outputs):
    def objective(t):
        scores = []
        for z in outputs:
            acc, f1, *_ = metrics(z, t)
            both = ((z >= t) == [0, 1]).all(1).mean()
            scores.append((acc + f1 + both) / 3)
        return np.mean(scores)

    t = max(np.arange(-40, 41) / 10, key=lambda v: (objective(v), -abs(v)))
    return t, objective(t)


def train(name, bi, expand=False, scale=False):
    if scale and not (expand and bi):
        raise ValueError("Scaling requires --expand --bi")
    torch.cuda.set_per_process_memory_fraction(0.65 if expand else 0.55)
    torch.manual_seed(702)
    random.seed(702)
    np.random.seed(702)
    judge = Single.load(
        "expanded" if scale else "replay-bi" if expand else "kev-reference"
    ).model
    judge.bi = bi
    judge.max_tokens = 2048
    rows, dev = splits(expand, scale)
    data = encode(judge, rows)
    dev = [encode(judge, d) for d in dev]
    print(
        "counts", len(data), [len(d) for d in dev], max(len(x) for r in data for x in r)
    )
    params = {k: p for k, p in judge.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=0.00015, fused=True)
    target = torch.tensor([0.0, 1.0], device="cuda")
    best = -1
    for i, (ids, x) in enumerate(batches(judge, data, 8, True)):
        judge.train()
        t = i * 8 / len(data)
        opt.param_groups[0]["lr"] = (0.00009 if scale else 0.00015) * min(
            1, 0.15 + t * 15, 1.12 - t
        )
        opt.zero_grad(set_to_none=True)
        chunks = x.chunk(2) if expand and x.shape[1] > 320 else [x]
        for micro in chunks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = judge(micro).reshape(-1, 2).float()
                loss = F.binary_cross_entropy_with_logits(z, target.expand_as(z))
                if expand:
                    # Smooth max of zero and the two signed errors in one request.
                    worst = torch.stack(
                        (torch.zeros_like(z[:, 0]), z[:, 0], -z[:, 1]), 1
                    )
                    loss = 0.5 * loss + 0.5 * worst.logsumexp(1).mean()
            (loss / len(chunks)).backward()
        torch.nn.utils.clip_grad_norm_(
            list(params.values()), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if i % 100 == 0:
            print("step", i, loss.item())
        if (i + 1) * 8 in (len(data) // 2, len(data)):
            scores = [predict(judge, d) for d in dev]
            threshold, q = choose(scores)
            print("dev", i + 1, threshold, q, [metrics(s, threshold) for s in scores])
            if q > best:
                best = q
                cfg = {
                    "name": name,
                    "arch": "kev",
                    "depth": 9,
                    "bi": bi,
                    "threshold": threshold,
                    "step": i + 1,
                    "dev_score": q,
                }
                (CACHE / f"{name}.json").write_text(json.dumps(cfg, indent=2))
                save_file(
                    {k: p.detach().cpu() for k, p in params.items()},
                    CACHE / f"{name}.safetensors",
                )


if __name__ == "__main__":
    train(
        sys.argv[1], "--bi" in sys.argv, "--expand" in sys.argv, "--scale" in sys.argv
    )
