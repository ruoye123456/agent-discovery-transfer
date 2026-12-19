"""FP16 offline predictions, plus sequential CUDA graph timing in a separate loop."""

import json
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

from agentdecision.training.adapters import merge
from agentdecision.training.train import BASE, OUT
from decision.generalist.data import read
from decision.generalist.service import Judge
from decision.generalist.train import batches, forward


@torch.inference_mode()
def score(names):
    rows = [json.loads(r) for r in (OUT / "benchmark.jsonl").open()]
    for split in ("external", "challenges"):
        rows.extend(read(split))
    for name in names:
        mini = name == "mini"
        path = BASE.parent / "joint-final" if mini else BASE
        judge = Judge(path, device="cuda", graph=False)
        threshold = judge.threshold
        if name not in ("mini", "v2"):
            update = load_file(OUT / f"{name}.safetensors")
            if name.startswith("lora"):
                update = merge(load_file(BASE / "model.safetensors"), update)
            status = judge.net.load_state_dict(update, strict=False)
            assert not status.unexpected_keys
            threshold = float(np.load(OUT / f"{name}.npz")["threshold"])
        data = np.zeros((len(rows), 2, 224), np.int32)
        for j, r in enumerate(rows):
            for y, p in enumerate(r["skills"]):
                ids = judge.enc.one(r["task"], p)
                data[j, y, : len(ids)] = ids
        logits = np.empty((len(rows), 2))
        for idx, x in batches(data, 64, False):
            logits[idx] = forward(judge.net, x, mini).reshape(-1, 2).cpu().numpy()
        np.savez(OUT / f"{name}-pred.npz", logits=logits, threshold=threshold)
        print(name, len(rows), threshold, flush=True)
        del judge


def timing():
    rows = read("external") + read("challenges")
    for name in ("modern-final", "agentdecision"):
        judge = Judge(BASE.parent / name)
        times = []
        for j, r in enumerate(rows[:16] + rows):
            for p in r["skills"]:
                start = time.perf_counter_ns()
                value = judge.decide(r["task"], p)
                if j >= 16:
                    times.append(((time.perf_counter_ns() - start) / 1e6, value))
        print(name, np.percentile([x[0] for x in times], [50, 95]))
        np.savetxt(
            f"agentdecision/results/time-{name}.csv",
            times,
            fmt="%.6f,%d",
            header="ms,yes",
            comments="",
        )
        del judge


if __name__ == "__main__":
    if sys.argv[1] == "timing":
        timing()
    else:
        score(sys.argv[1:])
