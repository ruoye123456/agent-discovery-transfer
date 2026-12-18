#!/usr/bin/env bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
py=decision/generalist/.venv/bin/python
export SKILL_MODEL="$2"
"$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894 --no-access-log &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for step in {1..90}; do
    kill -0 "$pid" || exit 1
    if curl -fs http://127.0.0.1:8894/openapi.json >/dev/null; then break; fi
    sleep 1
done
"$py" -m decision.generalist.benchmark "$1"
