"""Run from the repository root with uv run uvicorn discovery.inference.api:app."""

from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from discovery.inference.router import Router, TOOLS

slots = BoundedSemaphore(2)


@asynccontextmanager
async def lifespan(app):
    app.state.router = Router()
    yield


app = FastAPI(title="Evidence toolkit router", version="1.0.0", lifespan=lifespan)


class Text(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Document(Text):
    title: str = Field(min_length=1, max_length=240)
    text: str = Field(min_length=1, max_length=8000)


class Query(Text):
    question: str = Field(min_length=1, max_length=600)
    documents: list[Document] = Field(min_length=4, max_length=20)
    robust_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    available: list[str] = Field(default_factory=lambda: list(TOOLS), min_length=4, max_length=8)

    @model_validator(mode="after")
    def validate_inputs(self):
        if len(set(self.available)) != len(self.available) or set(self.available) - set(TOOLS):
            raise ValueError("Duplicate or unknown module")
        if len({(d.title, d.text) for d in self.documents}) != len(self.documents):
            raise ValueError("Duplicate passage")
        return self


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse(
        status_code=422, content={"detail": "Invalid request. See /docs for input limits."}
    )


@app.get("/healthz")
def health(request: Request):
    return {
        "status": "ready",
        "modules": TOOLS,
        "version": request.app.state.router.manifest["version"],
    }


@app.post("/v1/route")
def route(query: Query, request: Request):
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "Busy. Retry later.")
    try:
        docs = [(v.title, v.text) for v in query.documents]
        return request.app.state.router.recommend(
            query.question, docs, query.available, query.robust_weight
        )
    finally:
        slots.release()
