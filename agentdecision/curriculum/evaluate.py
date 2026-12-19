"""Evaluate selected adapters against frozen v3 on a separate hard-action holdout."""

import json

import numpy as np
import torch
from safetensors.torch import load_file

from agentdecision.curriculum.fit import BASE, ROOT, Inputs, batches, forward, holdout
from agentdecision.training.adapters import merge
from decision.generalist.service import Judge

NAMES = ["lora-square", "lora-uniform", "lora-tagged", "lora-robust"]


@torch.inference_mode()
def evaluate():
    model = Judge(BASE, device="cuda", graph=False)
    base = load_file(BASE / "model.safetensors")
    data = holdout(Inputs(BASE), "test")
    pack = {}
    for name in NAMES:
        directory = ROOT.parent / "model" if name == "lora-square" else ROOT / name
        cfg = json.loads((directory / "config.json").read_text())
        path = directory / "update.safetensors"
        model.net.load_state_dict(merge(base, load_file(path)), strict=False)
        scores = np.empty((len(data), 2))
        for idx, x in batches(data, 64, False):
            scores[idx] = forward(model.net, x, False).view(-1, 2).cpu().numpy()
        pack[name] = scores
        print(name, ((scores >= cfg["threshold"]) == [0, 1]).mean())
    np.savez_compressed(ROOT / "near-test.npz", **pack)


if __name__ == "__main__":
    evaluate()
