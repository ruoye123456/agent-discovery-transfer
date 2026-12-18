# Agent discovery under tool failures

**[New paper PDF](discovery/paper/main.pdf)** · **[Download the CPU model and API](https://github.com/ruoye123456/agent-discovery-transfer/releases/download/v1.0.0/evidence-router-1.0.0.tar.gz)** · [Code and reproduction](discovery/README.md) · [Test results](discovery/results/scores.csv)

The new study trains and evaluates a router for eight executable retrieval modules. It compares supervised learning, REINFORCE and hybrid training on 6,300 questions. The release contains the trained head, local ONNX encoder, tokenizer and a self-contained HTTP service. It works on a supplied passage pool. The earlier AgentSelect research is in [agentselect/](agentselect/).

## Repository guide

| Directory | Contents |
| --- | --- |
| [discovery](discovery/) | Current study, training, service and evaluation |
| [discovery/paper](discovery/paper/) | English paper and LaTeX sources |
| [discovery/runtime](discovery/runtime/) | Inference weights, encoder, tokenizer and checksums |
| [agentselect](agentselect/) | Earlier study on reuse bias, with separate results and reproduction guide |

## Local service

Run from the repository root. The bundled model needs no GPU or API key.

```bash
uv sync --locked
uv run --locked python -m discovery.tests.smoke
uv run --locked uvicorn discovery.inference.api:app --host 127.0.0.1 --port 8000
```

See the [model card](discovery/MODEL_CARD.md) and [reproduction guide](discovery/README.md). For the published v1.0.0 archive, use the README inside that archive.
