#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset SPLIT_SALT
uv sync --locked
test -f Dataset/PartII/queries.jsonl && test -f Dataset/mule/agents/merge.json || bash fetch.sh
sha256sum -c research/mule.sha256
for salt in '' replication; do
    SPLIT_SALT="$salt" uv run --locked python experiment.py
    SPLIT_SALT="$salt" uv run --locked python local.py
done
for salt in '' confirm; do
    SPLIT_SALT="$salt" uv run --locked python blocked.py
done
for job in mule learn adapt analyze sensitivity clusters report stress proxy checks; do
    uv run --locked python "$job.py"
done
