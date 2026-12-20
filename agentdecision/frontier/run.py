"""Paired adaptation and inference with one global development threshold."""

import random
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from agentdecision.frontier.data import (
    PUBLIC,
    ROOT,
    WORK,
    augment,
    diagnostic,
    training,
    traps,
)
from agentdecision.frontier.model import Judge

TEST = ["near", "cross", "external", "challenges", "blind"] + PUBLIC


def encode(model, rows):
    return [[model.encode(q, p) for p in (n, y)] for q, n, y in rows]


def batches(model, rows, size, train=False):
    lengths = np.array([max(map(len, r)) for r in rows])
    order = np.argsort(lengths + (np.random.uniform(0, 8, len(rows)) if train else 0))
    groups = [order[j : j + size] for j in range(0, len(rows), size)]
    if train:
        random.shuffle(groups)
    for ids in groups:
        width = int((max(lengths[ids]) + 7) // 8 * 8)
        arr = np.full((len(ids), 2, width), 0 if model.modern else -1, dtype=np.int32)
        for i, k in enumerate(ids):
            for y, seq in enumerate(rows[k]):
                arr[i, y, : len(seq)] = seq
        yield (
            ids,
            torch.as_tensor(arr.reshape(-1, width), dtype=torch.long, device="cuda"),
        )


@torch.no_grad()
def score(model, rows):
    model.eval()
    scores = np.zeros((len(rows), 2))
    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=next(model.parameters()).dtype != torch.float16,
    ):
        for ids, x in batches(
            model, rows, 32 if model.arch != "large" else (3 if model.offload else 12)
        ):
            scores[ids] = model(x).reshape(-1, 2).cpu().numpy()
    return scores


def select(z):
    def quality(t):
        hit = (z >= t) == [0, 1]
        return 0.5 * (hit.mean() + hit.all(1).mean())

    threshold = max(np.arange(-120, 121) / 10, key=lambda t: (quality(t), -abs(t)))
    return threshold, quality(threshold)


def train(model, name, loss_mode, dev):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    base, hard, new = training(curated=loss_mode in ("clean", "trap"))
    print(
        "training",
        len(base),
        len(hard),
        len(new),
        "params",
        sum(p.numel() for p in params.values()),
        flush=True,
    )
    peak = {"modern": 8e-5, "small": 1e-4, "large": 6e-5}[model.arch]
    opt = torch.optim.AdamW(params.values(), lr=peak, fused=True)
    bs = {"modern": 44, "small": 16, "large": 6}[model.arch]
    best = -1
    epochs = 3 if model.arch != "large" else 1
    start = time.monotonic()
    for epoch in range(epochs):
        rng = random.Random(700 + epoch)
        data = base + hard + new + augment(hard, 700 + epoch)
        if loss_mode == "trap":
            # Replace a fixed number of blocks to match the clean budget.
            idx = rng.sample(range(len(data) // 2), 400)
            counter = traps(880 + epoch)
            for j, k2 in enumerate(idx):
                data[2 * k2 : 2 * k2 + 2] = counter[2 * j : 2 * j + 2]
        if model.arch == "large":
            data = [
                data[2 * i + j]
                for i in rng.sample(range(len(data) // 2), 550)
                for j in (0, 1)
            ]
        rows = encode(model, data)
        for k, (_, x) in enumerate(batches(model, rows, bs, True)):
            t = (epoch + k * bs / len(rows)) / epochs
            opt.param_groups[0]["lr"] = peak * min(1, 0.12 + t * 15, 1.12 - t)
            model.train()
            opt.zero_grad(set_to_none=True)
            for part in x.split(4 if model.offload else len(x)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    n, p = model(part).reshape(-1, 2).unbind(1)
                    bce = (F.softplus(n) + F.softplus(-p)) * 0.5
                    worst = F.softplus(1 + torch.maximum(n, -p))
                    loss = (
                        bce
                        if loss_mode in ("bce", "clean", "trap")
                        else bce + 0.5 * worst
                    ).mean()
                (loss * (len(part) / len(x))).backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
            if k % 75 == 0:
                print(
                    epoch,
                    k,
                    round(time.monotonic() - start, 2),
                    round(loss.item(), 4),
                    flush=True,
                )
        z = score(model, dev)
        threshold, q = select(z)
        print("dev", epoch, threshold, q, flush=True)
        if q > best:
            best = q
            save_file(
                {k: p.detach().half().cpu() for k, p in params.items()},
                WORK / f"{name}.safetensors",
            )
    model.load_state_dict(load_file(WORK / f"{name}.safetensors"), strict=False)


def main(name):
    WORK.mkdir(parents=True, exist_ok=True)
    if "--control" in sys.argv:
        sys.argv.append("--full")
    torch.manual_seed(291)
    np.random.seed(291)
    random.seed(291)
    arch, mode = name.split("-")
    model = Judge(arch, mode != "base")
    dev = encode(model, diagnostic("near-dev") + diagnostic("cross-dev"))
    if mode != "base" and "--score" not in sys.argv and "--full" not in sys.argv:
        train(model, name, mode, dev)
    file = WORK / f"{name}.safetensors"
    if not file.exists():
        file = ROOT / "artifacts" / file.name
    if (
        not model.modern
        and mode != "base"
        and ("--score" in sys.argv or "--full" in sys.argv)
    ):
        model.load_state_dict(load_file(file), strict=False)
    if model.modern:
        from transformers import AutoModelForSequenceClassification

        from agentdecision.frontier.model import V3
        from agentdecision.training.adapters import merge

        file = ROOT.parent / "model/update.safetensors" if mode == "base" else file
        net = AutoModelForSequenceClassification.from_pretrained(
            V3, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
        )
        net.load_state_dict(
            merge(
                load_file(V3 / "model.safetensors"),
                {k.removeprefix("net."): v for k, v in load_file(file).items()},
            ),
            strict=False,
        )
        model.net = net.cuda().eval()
    if "--control" in sys.argv:
        from agentdecision.frontier.data import controls

        np.save(
            ROOT / "predictions" / f"{name}-control.npy",
            score(model, encode(model, controls())).reshape(-1, 4, 2),
        )
        return
    full = [(q, n, sorted(set(n + p))) for q, n, p in diagnostic("blind")]
    np.save(
        ROOT / "predictions" / f"{name}-full.npy",
        score(model, encode(model, full))[:, 1],
    )
    if "--full" in sys.argv:
        return
    results = {"dev": score(model, dev)}
    t, q = select(results["dev"])
    if name == "modern-base":
        t = -0.2
    print("frozen", name, t, q, flush=True)
    for split in TEST:
        z = score(model, encode(model, diagnostic(split)))
        results[split] = z
        print(name, split, ((z >= t) == [0, 1]).mean(), flush=True)
    np.savez_compressed(ROOT / "predictions" / f"{name}.npz", threshold=t, **results)


if __name__ == "__main__":
    main(sys.argv[1])
