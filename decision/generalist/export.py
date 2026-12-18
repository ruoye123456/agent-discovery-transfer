"""Create a self-contained FP16 directory without reference data or labels."""

import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file

from decision.generalist.data import WORK


def export(name, target):
    source = WORK / name
    base = Path("cache") / ("modern" if name.startswith("modern") else "mini")
    target.mkdir(exist_ok=True, parents=True)
    shutil.copy(base / "tokenizer.json", target)
    shutil.copy(source / "config.json", target)
    state = load_file(source / "model.safetensors")
    save_file(
        {k: v.half() for k, v in state.items()},
        target / "model.safetensors",
        metadata={"format": "pt"},
    )
    cut = np.load(source / "selection.npz")["threshold"]
    (target / "threshold.txt").write_text(f"{float(cut):.6f}\n")


if __name__ == "__main__":
    export(sys.argv[1], Path(sys.argv[2]))
