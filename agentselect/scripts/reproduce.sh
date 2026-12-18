#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset SPLIT_SALT
uv sync --locked
test -f Dataset/PartII/queries.jsonl && test -f Dataset/mule/agents/merge.json || bash agentselect/scripts/fetch.sh
sha256sum -c agentselect/research/mule.sha256
for salt in '' replication; do
    SPLIT_SALT="$salt" uv run --locked python -m agentselect.retrieval.experiment
    SPLIT_SALT="$salt" uv run --locked python -m agentselect.retrieval.local
done
for salt in '' confirm; do
    SPLIT_SALT="$salt" uv run --locked python -m agentselect.retrieval.blocked
done
for job in retrieval.mule retrieval.learn retrieval.adapt analysis.analyze analysis.sensitivity analysis.clusters analysis.report analysis.stress analysis.proxy tests.checks; do
    uv run --locked python -m "agentselect.$job"
done
