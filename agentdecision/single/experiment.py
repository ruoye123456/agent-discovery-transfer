"""One backbone per decision. Select only on dev; evaluate frozen exports separately."""

import argparse
import json
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from agentdecision.frontier.run import (
    ROOT,
    TEST,
    Judge,
    batches,
    diagnostic,
    encode,
    select,
)

from .teachers import CACHE, corpus, weights


def make(arch, bidirectional, tune, depth=5):
    if arch == "small":
        model = Judge("small", True)
        model.load_state_dict(
            load_file(ROOT / "artifacts/small-clean.safetensors"), strict=False
        )
        if bidirectional:
            # Change only the last four attention layers, preserving the pretrained prefix.
            def unmask(module, args, kwargs):
                kwargs["attention_mask"] = model.padding
                return args, kwargs

            for layer in model.net.model.layers[-4:]:
                layer.register_forward_pre_hook(unmask, with_kwargs=True)

            def padding(module, args):
                module.padding = args[0].ne(-1)[:, None, None, :]

            model.register_forward_pre_hook(padding)
        return model
    from .hybrid import Hybrid

    return Hybrid(arch, bidirectional, tune, depth)


@torch.no_grad()
def predict(model, rows):
    model.eval()
    out = np.empty((len(rows), 2))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ids, x in batches(model, rows, 12):
            out[ids] = model(x).float().reshape(-1, 2).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def devset(model):
    return encode(model, diagnostic("near-dev") + diagnostic("cross-dev"))


def fit(model, args, path):
    rows = corpus()
    # One sampling unit is a 2x2 block. No test prediction enters the loss.
    blocks = random.sample(range(len(rows) // 2), args.blocks)
    ix = np.array([2 * i + j for i in blocks for j in (0, 1)])
    data = encode(model, [rows[i] for i in ix])
    dev = devset(model)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=args.lr, fused=True)
    labels = torch.tensor([0.0, 1.0], device="cuda")
    importance = torch.ones(len(ix), device="cuda")
    targets = labels.expand(len(ix), 2)
    if args.transfer:
        config = json.loads((ROOT / "artifacts/duo.json").read_text())
        teacher = config["bias"] + sum(
            w * np.load(CACHE / (k.split("-")[0] + ".npy"))[ix]
            for k, w in config["weights"].items()
        )
        soft = torch.as_tensor(teacher, device="cuda").sigmoid()
        # Disagreement increases attention, but cannot flip the reference label.
        error = (soft - labels).abs()
        targets = 0.8 * targets + 0.2 * soft
        importance = torch.as_tensor(weights()[ix], device="cuda", dtype=torch.float32)
        importance *= 1 + error.mean(1)
        importance /= importance.mean()
    print(
        "train",
        len(ix) * 2,
        "decisions",
        sum(p.numel() for p in params.values()),
        "params",
    )
    best = -1
    if args.robust:
        # Two Gaussian option perturbations reduce to one log-odds perturbation.
        nodes, probs = np.polynomial.hermite.hermgauss(7)
        noise = torch.tensor(2 * 0.35 * nodes, device="cuda", dtype=torch.float32)
        mass = torch.tensor(probs / np.sqrt(np.pi), device="cuda", dtype=torch.float32)
    start = time.perf_counter()
    for e in range(args.epochs):
        model.train()
        for i, (ids, x) in enumerate(batches(model, data, 8, True)):
            t = (e + i * 8 / len(data)) / args.epochs
            opt.param_groups[0]["lr"] = args.lr * min(1, 0.15 + 12 * t, 1.1 - t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x).reshape(-1, 2).float()
                bce = F.binary_cross_entropy_with_logits(
                    z, targets[ids], reduction="none"
                )
                loss = (importance[ids] * bce.mean(1)).mean()
                if args.robust:
                    t0 = targets[ids].unsqueeze(-1)
                    logits = z.unsqueeze(-1) + noise
                    p = logits.sigmoid()
                    spherical = (p * t0 + (1 - p) * (1 - t0)) / (
                        p.square() + (1 - p).square()
                    ).sqrt()
                    risk = (F.softplus(logits) - logits * t0 - 0.5 * spherical) @ mass
                    # Penalize wrong ordering on a matched request even at a good average BCE.
                    rank = F.softplus(1 + z[:, 0] - z[:, 1])
                    loss = (
                        0.5 * loss
                        + (importance[ids] * (0.5 * risk.mean(1) + 0.25 * rank)).mean()
                    )
                if args.center:
                    # The absolute midpoint must be smaller than half the gap
                    # for both decisions to be correct at zero (apart from ties).
                    midpoint = z.mean(1)
                    loss = loss + 0.15 * F.smooth_l1_loss(
                        midpoint, torch.zeros_like(midpoint)
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i % 40 == 0:
                print(e, i, round(time.perf_counter() - start, 1), loss.item())
        scores = predict(model, dev)
        threshold, quality = select(scores)
        print("dev", e, threshold, quality, metrics(scores, threshold))
        if quality > best:
            best = quality
            save_file(
                {k: p.detach().cpu() for k, p in params.items()},
                path.with_suffix(".safetensors"),
            )
            path.with_suffix(".json").write_text(
                json.dumps(dict(vars(args), threshold=threshold, epoch=e), indent=2)
            )


def metrics(z, threshold):
    pred = z >= threshold
    fp, fn = int(pred[:, 0].sum()), int((~pred[:, 1]).sum())
    tp = len(z) - fn
    return [1 - (fp + fn) / z.size, 2 * tp / (2 * tp + fp + fn), fp, fn]


def evaluate(model, threshold, path):
    results = {}
    scores = {}
    for key in TEST[:5]:
        z = predict(model, encode(model, diagnostic(key)))
        scores[key] = z
        results[key] = metrics(z, threshold)
        print(key, results[key])
    results["macro"] = np.mean(list(results.values()), axis=0)[:2].tolist()
    print("macro", results["macro"])
    path.with_suffix(".metrics.json").write_text(json.dumps(results, indent=2))
    np.savez(path.with_suffix(".npz"), threshold=threshold, **scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument(
        "--arch", choices=["small", "chinese", "kev", "compact"], default="chinese"
    )
    parser.add_argument("--bi", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument(
        "--mode", choices=["train", "base", "eval", "bench"], default="train"
    )
    parser.add_argument("--blocks", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=8e-5)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.23)
    torch.manual_seed(291)
    random.seed(291)
    np.random.seed(291)
    path = CACHE / args.name
    if args.mode in ("eval", "bench"):
        cfg = json.loads(path.with_suffix(".json").read_text())
        model = make(cfg["arch"], cfg["bi"], True, cfg.get("depth", 5))
        state = load_file(path.with_suffix(".safetensors"))
        assert state.keys() == {
            k for k, p in model.named_parameters() if p.requires_grad
        }
        model.load_state_dict(state, strict=False)
        if args.mode == "bench":
            from .latency import measure

            measure(model.eval(), cfg["threshold"], path)
        else:
            evaluate(model, cfg["threshold"], path)
    else:
        model = make(args.arch, args.bi, args.mode == "train", args.depth)
        if args.mode == "base":
            print("dev", metrics(predict(model, devset(model)), 0))
            evaluate(model, 0, path)
        else:
            fit(model, args, path)


if __name__ == "__main__":
    main()
