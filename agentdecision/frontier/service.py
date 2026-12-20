"""A local one-token decision API. Never calls remote services."""

import json
import os
import threading
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from safetensors.torch import load_file

from agentdecision.frontier.data import ROOT
from agentdecision.frontier.model import Judge
from decision.generalist.service import Query


class Local:
    def __init__(self, name, graph=True):
        arch, mode = name.split("-")
        if arch not in ("small", "large") or mode not in (
            "base",
            "pair",
            "bce",
            "clean",
        ):
            raise ValueError("Expected a released Qwen decision model")
        self.judge = Judge(arch, mode != "base")
        if mode != "base":
            update = load_file(ROOT / "artifacts" / f"{name}.safetensors")
            trainable = {k for k, v in self.judge.named_parameters() if v.requires_grad}
            if update.keys() != trainable:
                raise ValueError("Adapter mismatch")
            self.judge.load_state_dict(update, strict=False)
        self.judge.eval()
        self.threshold = json.loads(
            (ROOT / "artifacts" / "thresholds.json").read_text()
        )[name]
        self.lock = threading.Lock()
        self.graph = graph
        self.plans = {}

    @torch.inference_mode()
    def prepare(self, width):
        x = torch.zeros((1, width), dtype=torch.long, device="cuda")
        embed = (
            self.judge.net.model.embed_tokens(x.cpu()).cuda()
            if self.judge.offload
            else None
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            for _ in range(3):
                self.judge(x, embed)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                score = self.judge(x, embed)
        torch.cuda.current_stream().wait_stream(stream)
        self.plans[width] = (x, graph, score, embed)

    def decide(self, task, skills):
        return bool(skills) and self.score(task, skills) >= self.threshold

    @torch.inference_mode()
    def score(self, task, skills):
        if any("<|im_" in s or "<|endoftext|>" in s for s in [task, *skills]):
            raise ValueError("Reserved tokenizer delimiters")
        ids = self.judge.encode(task, skills)
        with self.lock:
            width = next(v for v in (192, 320, 512) if v >= len(ids))
            if not self.graph:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return self.judge(torch.tensor([ids], device="cuda")).item()
            if width not in self.plans:
                self.prepare(width)
            x, graph, score, embed = self.plans[width]
            cpu = torch.tensor([ids + [-1] * (width - len(ids))])
            x.copy_(cpu)
            if embed is not None:
                embed.copy_(self.judge.net.model.embed_tokens(cpu.clamp_min(0)))
            graph.replay()
            return score.item()


class Ensemble:
    def __init__(self, name, graph=True):
        from agentdecision.frontier.export import DEST
        from decision.generalist.service import Judge as Encoder

        config = json.loads((ROOT / "artifacts" / f"{name}.json").read_text())
        self.bias = config["bias"]
        self.encoder = Encoder(DEST, graph=graph)
        weights = config["weights"]
        self.encoder_weight = weights.pop("modern-clean")
        self.decoders = [(weight, Local(key, graph)) for key, weight in weights.items()]

    def decide(self, task, skills):
        if not skills:
            return False
        ids = self.encoder.enc.one(task, skills)
        score = self.bias + self.encoder_weight * self.encoder.score(ids)
        for weight, decoder in self.decoders:
            score += weight * decoder.score(task, skills)
        return score >= 0


def load(name, graph=True):
    cls = Ensemble if name in ("duo", "trio") else Local
    return cls(name, graph)


def screen(model, task, skills, closure=False):
    from itertools import combinations

    skills = sorted(set(skills))
    if model.decide(task, skills):
        return True
    return (
        closure
        and len(skills) == 3
        and any(model.decide(task, list(pair)) for pair in combinations(skills, 2))
    )


@asynccontextmanager
async def lifespan(app):
    app.state.model = load(
        os.environ["FRONTIER_MODEL"], graph=os.getenv("CUDA_GRAPH", "1") == "1"
    )
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/decide")
def decide(q: Query, request: Request) -> bool:
    try:
        return screen(
            request.app.state.model, q.task, q.skills, os.getenv("CLOSURE") == "1"
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
