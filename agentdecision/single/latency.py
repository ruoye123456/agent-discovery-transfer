"""Synchronous batch-one serving. The graph captures only the GPU calculation."""

import json
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

import numpy as np
import torch
from safetensors.torch import load_file

from agentdecision.frontier.data import diagnostic

from .teachers import CACHE


class Single:
    def __init__(self, model, threshold):
        self.model = model.eval()
        self.threshold = threshold
        self.lock = Lock()
        self.graphs = {}

    @classmethod
    def load(cls, name):
        from .experiment import make

        if not name or Path(name).name != name or "." in name:
            raise ValueError("Expected a local model name")
        path = Path(__file__).parent / "artifacts" / name
        if not path.with_suffix(".json").exists():
            path = CACHE / name
        cfg = json.loads(path.with_suffix(".json").read_text())
        model = make(cfg["arch"], cfg["bi"], True, cfg.get("depth", 5))
        update = load_file(path.with_suffix(".safetensors"))
        if update.keys() != {k for k, p in model.named_parameters() if p.requires_grad}:
            raise ValueError("Adapter and backbone do not match")
        model.load_state_dict(update, strict=False)
        return cls(model, cfg["threshold"])

    def capture(self, cpu):
        x = cpu.cuda()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            for _ in range(3):
                self.model(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                z = self.model(x)
        torch.cuda.current_stream().wait_stream(stream)
        return x, graph, z

    @torch.inference_mode()
    def decide(self, task, skills):
        if (
            not isinstance(task, str)
            or not task.strip()
            or not isinstance(skills, list)
            or not all(isinstance(s, str) and s.strip() for s in skills)
        ):
            raise ValueError("Expected a task and a list of skills")
        if not skills:
            return False
        ids = self.model.encode(task, skills)
        widths = (
            (128, 192, 320, 512)
            if self.model.arch in ("compact", "kev")
            else (192, 320, 512)
        )
        width = next(w for w in widths if len(ids) <= w)
        cpu = torch.tensor([ids + [-1] * (width - len(ids))])
        with self.lock:
            if width not in self.graphs:
                self.graphs[width] = self.capture(cpu)
            x, graph, z = self.graphs[width]
            x.copy_(cpu)
            graph.replay()
            return z.item() >= self.threshold


def measure(model, threshold, path: Path):
    service = Single(model, threshold)
    pairs = [(q, t) for q, n, p in diagnostic("blind") for t in (n, p)]
    for q, t in pairs:
        service.decide(q, t)
    ms = []
    pred = []
    for q, t in pairs:
        start = perf_counter_ns()
        y = service.decide(q, t)
        ms.append((perf_counter_ns() - start) / 1e6)
        pred.append(y)
    expected = np.load(path.with_suffix(".npz"))["blind"].flatten() >= threshold
    summary = {
        "device": torch.cuda.get_device_name(),
        "calls": len(ms),
        "median": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)),
        "changed": int(np.sum(expected != pred)),
        "widths": list(service.graphs),
    }
    print(summary)
    path.with_suffix(".latency.json").write_text(
        json.dumps(dict(summary, ms=ms, pred=pred))
    )
