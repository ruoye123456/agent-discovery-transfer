# Evidence toolkit router 1.0.0

For English multi-hop evidence retrieval over 4–20 supplied documents. Linux x86-64 CPU, Python 3.13 and uv. The encoder, tokenizer and trained hybrid head are included. No PyTorch, GPU, API key or model download is needed. The first uv sync obtains package dependencies.

```bash
uv sync --locked
uv run --locked python -m discovery.tests.smoke
uv run --locked uvicorn discovery.inference.api:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
```

From a second shell in this directory run

```bash
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/v1/route -H 'Content-Type: application/json' --data-binary @discovery/example.json
```

The model returns a four-module configuration, zero-based input positions for the nominal retrieval and each outage, and their intersection. The optional available field accepts four to eight distinct module names listed at /healthz. Set robust_weight in [0,1] to trade nominal quality for common evidence. The default 1 maximizes predicted joint coverage. A value of 0.5 is a compromise. The intersection describes stability, not correctness. The insufficient_common_evidence flag means fewer than two documents survive, below the training task's minimum. See /docs for schema details.

The inputs are a question and a list of title/text pairs. Each document must be distinct. No external URLs are fetched. The process recomputes paths locally, without writing user text to disk. Use a gateway for TLS, authentication, request-size limits, rate controls and monitoring. The handler admits two simultaneous inference calls per worker and returns 503 when saturated. The local HTTP listener is intended for a trusted host. Test the deployment on your own traffic before exposing it. Docker builds use this directory as context.

Scope and limits are documented in the [research repository](https://github.com/ruoye123456/agent-discovery-transfer/tree/main/discovery). The included encoder license and upstream notice are under discovery/runtime/.
