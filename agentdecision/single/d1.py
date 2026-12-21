"""LiquidAI d1-2B, frozen text-only evaluation. Run as a module at the repo root."""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

from agentdecision.frontier.data import PUBLIC, diagnostic
from agentdecision.frontier.evaluation.report import (
    ACTION,
    ROOT,
    groups,
    reference,
    trial,
)
from decision.generalist.data import read

from .experiment import metrics
from .hybrid import QUESTION
from .teachers import CACHE

BASE = Path("cache/d1")
RESULTS = Path(__file__).parent / "results"
REV = "8d1a2371d74692795ed438fef5c425f2978c80f0"
QUERY = {"complete": {"type": "noul", "instructions": QUESTION}}


def verify(weights=True):
    manifest = json.loads((BASE / "info.json").read_text())
    assert manifest["sha"] == REV
    files = {f["rfilename"]: f for f in manifest["siblings"]}
    for key in [
        k for k in files if "/" not in k and k.endswith((".json", ".py", ".jinja"))
    ]:
        b = (BASE / key).read_bytes()
        d = files[key]
        actual = (
            hashlib.sha256(b).hexdigest()
            if "lfs" in d
            else hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
        )
        if actual != d.get("lfs", {}).get("sha256", d["blobId"]):
            raise ValueError(key)
    if weights:
        with (BASE / "model.safetensors").open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f"
            ):
                raise ValueError("Incorrect d1 weights")


def native():
    # Same base classes as modeling_d1_lfm3_vl.py. Skip torchvision processor
    # registration, which is unnecessary for text and absent in the locked env.
    from cache.d1 import native_lfm3  # noqa: F401
    from cache.d1.configuration_lfm3_vl import Lfm3VlConfig, Lfm3VlVisionConfig
    from cache.d1.lfm3 import Lfm3SystemOne
    from cache.d1.modeling_lfm3_vl import (
        Lfm3VlForConditionalGeneration,
        Lfm3VlVisionModel,
    )

    for cfg in (Lfm3VlConfig, Lfm3VlVisionConfig):
        AutoConfig.register(cfg.model_type, cfg, exist_ok=True)
    AutoModel.register(Lfm3VlVisionConfig, Lfm3VlVisionModel, exist_ok=True)

    class D1Model(Lfm3SystemOne, Lfm3VlForConditionalGeneration):
        compiled_parts = ("vision_tower", "multi_modal_projector")

    return D1Model


def state(q, skills):
    return (
        "Task: "
        + q
        + "\nTeam skills:\n"
        + "\n".join("- " + s for s in sorted(set(skills)))
    )


def probability(response):
    return response["answers"]["complete"]["noul"]


def predict(model, rows):
    prompts = [(state(q, t), QUERY) for q, n, p in rows for t in (n, p)]
    values = []
    for i in range(0, len(prompts), 32):
        values.extend(
            probability(r) for r in model.system_one_batch(prompts[i : i + 32])
        )
    z = np.array(values).reshape(len(rows), 2)
    assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1
    return z


def measure(model, mode, offline):
    requests = [(q, t) for q, n, p in diagnostic("blind") for t in (n, p)]

    def run(q, t):
        return probability(model.system_one(state(q, t), QUERY))

    for q, t in requests:
        run(q, t)
    times, probs = [], []
    for q, t in requests:
        start = perf_counter_ns()
        prob = run(q, t)
        times.append((perf_counter_ns() - start) / 1e6)
        probs.append(prob)
    z = np.array(probs).reshape(-1, 2)
    changed = int(np.sum((z >= 0.5) != (offline >= 0.5)))
    summary = [
        mode,
        len(times),
        np.median(times),
        np.percentile(times, 95),
        changed,
        *metrics(z, 0.5)[:2],
    ]
    print(summary, flush=True)
    np.savez(BASE / (mode + ".npz"), ms=times, p=probs)
    return summary


def write(name, header, rows):
    with (RESULTS / f"d1-{name}.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header.split())
        out.writerows(rows)


def report(data):
    result = []
    for split, z in data.items():
        result.append([split, z.size, *metrics(z, 0.5)])
    for name, keys in [("action-macro", ACTION), ("public-macro", PUBLIC)]:
        avg = np.mean([metrics(data[k], 0.5)[:2] for k in keys], axis=0)
        result.append([name, "", *avg, "", ""])
    write("scores", "split decisions accuracy f1 fp fn", result)
    trio = np.load(ROOT / "predictions/trio.npz")
    kev = np.load(CACHE / "kev-reference.npz")
    draws = []
    for k in ACTION:
        pred = np.stack(
            [
                data[k] >= 0.5,
                reference(k)[0] >= 0.5,
                trio[k] >= 0,
                kev[k] >= kev["threshold"],
            ]
        )
        draws.append(
            trial(
                pred,
                groups(k, len(data[k])),
                812 + ACTION.index("near" if k == "cross" else k),
            )
        )
    avg = np.mean(draws, axis=0)
    intervals = []
    for j, name in enumerate(("jev-1.16", "trio", "kev-reference"), 1):
        for i, metric in enumerate(("accuracy", "positive_f1")):
            intervals.append(
                [
                    name,
                    metric,
                    *np.percentile((avg[:, 0, i] - avg[:, j, i]) * 100, [2.5, 97.5]),
                ]
            )
    write("paired", "baseline metric lo95_pp hi95_pp", intervals)


@torch.inference_mode()
def main():
    verify()
    torch.cuda.set_per_process_memory_fraction(0.25)
    model, info = native().from_pretrained(
        str(BASE), local_files_only=True, dtype=torch.bfloat16, output_loading_info=True
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(k):
            raise ValueError((k, info[k][:5]))
    model = model.cuda().eval()
    model.engine.token_budget = 1024
    torch.cuda.empty_cache()
    print("loaded", model.engine.attention, flush=True)
    data = {}
    for k in ["dev", *ACTION, *PUBLIC, "Go-AgentSelect"]:
        if k == "Go-AgentSelect":
            rows = [
                (r["task"], *r["skills"])
                for s in ("shared", "blind", "confirm")
                for r in sorted(read(s), key=lambda r: r["id"])
            ]
        elif k == "dev":
            rows = diagnostic("near-dev") + diagnostic("cross-dev")
        else:
            rows = diagnostic(k)
        data[k] = predict(model, rows)
        print(k, data[k].size, metrics(data[k], 0.5), flush=True)
        np.savez(BASE / "predictions.npz", **data)
    data["Go-pooled"] = np.concatenate(
        [data[k] for k in ("Go-AgentSelect", "external", "challenges")]
    )
    assert data["Go-pooled"].size == 1456
    report(data)
    times = [measure(model, "native", data["blind"])]
    header = "mode calls median_ms p95_ms changed served_acc served_f1"
    write("timing", header, times)
    from .d1_graph import Graph

    model.engine._slot_logits = Graph(model)
    times.append(measure(model, "graph", data["blind"]))
    write("timing", header, times)
    native_p = np.load(BASE / "native.npz")["p"]
    graph_p = np.load(BASE / "graph.npz")["p"]
    print("graph buckets", list(model.engine._slot_logits.plans))
    print("graph vs native flips", int(((native_p >= 0.5) != (graph_p >= 0.5)).sum()))
    print("peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20)


if __name__ == "__main__":
    main()
