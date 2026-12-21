"""Train-only soft labels. Jev supplies taxonomy, never test decisions."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from agentdecision.curriculum.fit import strata
from agentdecision.frontier.data import ROOT, augment, training
from agentdecision.frontier.run import Judge, batches, encode

CACHE = Path("cache/single")


def corpus():
    base, hard, curated = training(curated=True)
    # Keep both crossed requests and replay one additional requirement.
    return hard + augment(hard, 291) + base + curated


def weights():
    flags = strata().sum(1)
    emphasis = 1 + np.minimum(2, flags * len(flags) / 3)
    w = np.ones(len(corpus()))
    w[: 4 * len(flags)] = np.tile(np.repeat(emphasis, 2), 2)
    return w


@torch.no_grad()
def teach(arch):
    model = Judge(arch, True).eval()
    update = load_file(ROOT / f"artifacts/{arch}-clean.safetensors")
    assert update.keys() == {k for k, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(update, strict=False)
    rows = encode(model, corpus())
    z = np.empty((len(rows), 2), dtype=np.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (ids, x) in enumerate(batches(model, rows, 24)):
            z[ids] = model(x).reshape(-1, 2).cpu().numpy()
            if i % 50 == 0:
                print(arch, i)
    assert np.isfinite(z).all()
    np.save(CACHE / f"{arch}.npy", z)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.22)
    for name in ("modern", "small"):
        teach(name)
        torch.cuda.empty_cache()
