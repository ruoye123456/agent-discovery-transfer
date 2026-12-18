"""Local binary prediction for a union of skills. No network calls."""

from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from decision import text
from decision.features import MODEL, Index


class Head:
    def __init__(self, suffix=""):
        with np.load(MODEL / ("head" + suffix + ".npz")) as f:
            self.spec = dict(f)

    def __call__(self, x):
        p = self.spec
        h = ((x - p["mu"]) / p["sd"]).clip(-8, 8)
        for i in (0, 2, 4):
            h = h @ p[f"p{i}"].transpose(0, 2, 1) + p[f"p{i + 1}"][:, None, :]
            if i != 4:
                h = np.maximum(0, h)
        return h.mean(0).ravel() >= p["threshold"]


class Judge:
    def __init__(self):
        self.idx = Index()
        self.names = {s.split(" — ", 1)[0].strip(): s for s in self.idx.ids}
        self.names.update({s.strip(): s for s in self.idx.ids})
        self.catalog = Head()
        self.open = Head("-text")
        text.start()

    def decide(self, task, skills):
        panel = sorted(
            {
                self.names.get(s.strip("<>").replace("&&", " / ").strip(), s)
                if s not in self.idx.ids
                else s
                for s in skills
            }
        )
        if not panel:
            return False
        if all(s in self.idx.ids for s in panel):
            x = self.idx.features(self.idx.retrieve(task), panel)
            return bool(self.catalog(x[None])[0])
        return bool(self.open(text.features(task, panel)[None])[0])


Skill = Annotated[
    str,
    StringConstraints(
        strip_whitespace=False, min_length=1, max_length=800, pattern=r"\S"
    ),
]


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    skills: list[Skill] = Field(max_length=32)


@asynccontextmanager
async def lifespan(app):
    app.state.judge = Judge()
    yield


app = FastAPI(title="Agent skill sufficiency", lifespan=lifespan)


@app.post("/decide")
def decide(q: Query, request: Request) -> bool:
    return request.app.state.judge.decide(q.task, q.skills)
