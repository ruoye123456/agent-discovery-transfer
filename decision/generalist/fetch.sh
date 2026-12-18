#!/usr/bin/env bash
set -euo pipefail
for name in mini modern; do
    repo=cross-encoder/ms-marco-MiniLM-L-6-v2
    if [[ $name == modern ]]; then repo=answerdotai/ModernBERT-base; fi
    mkdir -p cache/"$name"
    for file in config.json tokenizer.json model.safetensors; do
        curl -fLsS --retry 3 "https://huggingface.co/$repo/resolve/main/$file" -o "cache/$name/$file"
    done
done
sha256sum -c decision/generalist/source.sha256
