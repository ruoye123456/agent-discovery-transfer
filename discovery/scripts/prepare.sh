#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv sync --locked
test -f cache/qa/music.jsonl || bash discovery/scripts/fetch.sh
(cd cache/qa && sha256sum -c ../../discovery/research/data.sha256)
for job in experiments.data inference.encode experiments.run; do uv run --locked python -m "discovery.$job"; done
