#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dst=$(mktemp -d)
mkdir -p ../dist "$dst/evidence-router/discovery/runtime"
cp deploy/{README.md,Dockerfile,pyproject.toml,uv.lock,.python-version} "$dst/evidence-router/"
mkdir "$dst/evidence-router/discovery/inference"
cp inference/*.py "$dst/evidence-router/discovery/inference/"
mkdir "$dst/evidence-router/discovery/tests"
cp tests/smoke.py "$dst/evidence-router/discovery/tests/"
cp example.json "$dst/evidence-router/discovery/"
cp runtime/{LICENSE,NOTICE,head.npz,model.onnx,tokenizer.json,manifest.json} "$dst/evidence-router/discovery/runtime/"
tar -czf ../dist/evidence-router-1.0.0.tar.gz -C "$dst" evidence-router
sha256sum ../dist/*.tar.gz
