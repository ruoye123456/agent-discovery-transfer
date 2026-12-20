"""Merge the local encoder adapter using the verified ModernBERT base."""

import hashlib
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

from agentdecision.frontier.data import ROOT
from agentdecision.training.adapters import merge
from agentdecision.training.export import BASE, CHECKPOINT

DEST = Path("dist/generalist/modern-clean")


def export():
    meta = json.loads((CHECKPOINT / "config.json").read_text())
    for path, key in [("model.safetensors", "base"), ("tokenizer.json", "tokenizer")]:
        with (BASE / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta[key]:
                raise ValueError(path)
    DEST.mkdir(parents=True, exist_ok=True)
    for file in ["config.json", "tokenizer.json", "LICENSE"]:
        shutil.copy(BASE / file, DEST / file)
    delta = {
        k.removeprefix("net."): v
        for k, v in load_file(ROOT / "artifacts" / "modern-clean.safetensors").items()
    }
    base = load_file(BASE / "model.safetensors")
    update = merge(base, delta)
    assert all(base[k].shape == v.shape for k, v in update.items())
    save_file(base | update, DEST / "model.safetensors", metadata={"format": "pt"})
    threshold = json.loads((ROOT / "artifacts" / "thresholds.json").read_text())[
        "modern-clean"
    ]
    (DEST / "threshold.txt").write_text(f"{threshold}\n")


if __name__ == "__main__":
    export()
