"""Read JSON lines on stdin, one Boolean per task and skill list."""

import argparse
import json
import sys

import torch

from .latency import Single


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.23)
    model = Single.load(args.name)
    for line in sys.stdin:
        data = json.loads(line)
        print(json.dumps(model.decide(data["task"], data["skills"])), flush=True)


if __name__ == "__main__":
    main()
