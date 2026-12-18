"""Binary sufficiency API. Weights and tokenizer only, no historical data."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

import torch
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from transformers import AutoModelForSequenceClassification

from decision.generalist.inputs import Inputs


def forward(net, x, mini):
    args = {"input_ids": x, "attention_mask": x.ne(0)}
    if mini:
        args["token_type_ids"] = (x.eq(102).cumsum(1) - x.eq(102).long()).clamp(max=1)
    return net(**args).logits.flatten().float()


class Judge:
    @torch.inference_mode()
    def __init__(self, path, device=None, graph=True):
        self.lock = Lock()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.gpu = self.device.type == "cuda"
        self.net = (
            AutoModelForSequenceClassification.from_pretrained(
                str(path),
                local_files_only=True,
                attn_implementation="sdpa",
                dtype=torch.float16 if self.gpu else torch.float32,
            )
            .to(self.device)
            .eval()
        )
        self.mini = self.net.config.model_type == "bert"
        self.enc = Inputs(path)
        self.threshold = float((Path(path) / "threshold.txt").read_text())
        self.graph = None
        if self.gpu and graph:
            self.buf = torch.zeros((1, 224), dtype=torch.long, device=self.device)
            self.buf[0, 0] = self.enc.cls
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward(self.net, self.buf, self.mini)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = forward(self.net, self.buf, self.mini)

    @torch.inference_mode()
    def score(self, ids):
        if self.graph is None:
            x = torch.tensor([ids], device=self.device)
            return forward(self.net, x, self.mini).item()
        with self.lock:
            self.buf.copy_(torch.tensor([ids + [0] * (224 - len(ids))]))
            self.graph.replay()
            return self.out.item()

    def decide(self, task, skills):
        if not skills:
            return False
        return self.score(self.enc.one(task, skills)) >= self.threshold


Skill = Annotated[str, StringConstraints(min_length=1, max_length=1200, pattern=r"\S")]


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(min_length=1, max_length=2400, pattern=r"\S")
    skills: list[Skill] = Field(max_length=32)


@asynccontextmanager
async def lifespan(app):
    app.state.judge = Judge(
        os.environ.get("SKILL_MODEL", "dist/generalist/modern-final"),
        graph=os.getenv("CUDA_GRAPH", "1") == "1",
    )
    yield


app = FastAPI(title="Task and team sufficiency", lifespan=lifespan)


@app.post("/decide")
def decide(q: Query, request: Request) -> bool:
    return request.app.state.judge.decide(q.task, q.skills)
