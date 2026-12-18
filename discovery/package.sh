#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dst=$(mktemp -d)
mkdir -p ../dist "$dst/evidence-router/runtime"
cp deploy/{README.md,Dockerfile,pyproject.toml,uv.lock,.python-version} "$dst/evidence-router/"
cp router.py api.py encode.py engine.py policy.py smoke.py example.json "$dst/evidence-router/"
cp runtime/{LICENSE,NOTICE,head.npz,model.onnx,tokenizer.json,manifest.json} "$dst/evidence-router/runtime/"
tar -czf ../dist/evidence-router-1.0.0.tar.gz -C "$dst" evidence-router
sha256sum ../dist/*.tar.gz
