"""Materialize a self-contained model, leaving the original release untouched."""

import argparse
import json

from agentdecision.curriculum.tag import ROOT
from agentdecision.training.export import DEST, merge

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["lora-uniform", "lora-tagged", "lora-robust"],
        default=json.loads((ROOT / "selection.json").read_text())["selected"],
    )
    name = parser.parse_args().mode
    merge(ROOT / name, DEST.parent / name)
