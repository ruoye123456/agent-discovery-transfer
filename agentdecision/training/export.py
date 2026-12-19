"""Reconstruct a self-contained offline model from the verified v2 base."""

import hashlib
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

BASE = Path("dist/generalist/modern-final")
CHECKPOINT = Path("agentdecision/model")
DEST = Path("dist/generalist/agentdecision")


def merge(folder=CHECKPOINT, dest=DEST):
    meta = json.loads((folder / "config.json").read_text())
    for path, key in [
        (BASE / "model.safetensors", "base"),
        (BASE / "tokenizer.json", "tokenizer"),
        (folder / "update.safetensors", "update"),
    ]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta[key]:
                raise ValueError(f"Checksum failed for {path}")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "tokenizer.json", "LICENSE"]:
        shutil.copy(BASE / name, dest / name)
    shutil.copy(folder / "NOTICE", dest / "NOTICE")
    weights = load_file(BASE / "model.safetensors")
    update = load_file(folder / "update.safetensors")
    if meta["mode"].startswith("lora"):
        from agentdecision.training.adapters import merge as merge_adapter

        update = merge_adapter(weights, update)
    for k, v in update.items():
        if weights[k].shape != v.shape:
            raise ValueError(k)
    save_file(weights | update, dest / "model.safetensors", metadata={"format": "pt"})
    (dest / "threshold.txt").write_text(str(meta["threshold"]) + "\n")
    print(dest)


if __name__ == "__main__":
    merge()
