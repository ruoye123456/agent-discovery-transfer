#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
run_train() {
    uv run --project discovery/training --default-index https://pypi.tuna.tsinghua.edu.cn/simple --locked python -m discovery.training.train "$@"
}
run_train
for name in Hotpot 2Wiki MuSiQue; do
    run_train --exclude "$name"
done
