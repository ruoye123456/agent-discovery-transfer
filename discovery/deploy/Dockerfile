FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /srv
ENV UV_NO_DEV=1 UV_LINK_MODE=copy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY *.py example.json ./
COPY runtime ./runtime
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["/srv/.venv/bin/python","-c","import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz',timeout=3)"]
CMD ["/srv/.venv/bin/uvicorn","api:app","--host","0.0.0.0","--port","8000","--limit-concurrency","16"]
