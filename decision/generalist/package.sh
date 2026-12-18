#!/usr/bin/env bash
set -euo pipefail
name=$1
dir=dist/generalist/$name-final
case "$name" in
  modern) repo=answerdotai/ModernBERT-base ;;
  joint) repo=cross-encoder/ms-marco-MiniLM-L6-v2 ;;
  *) exit 2 ;;
esac
cp discovery/runtime/LICENSE "$dir"
printf 'Derived from https://huggingface.co/%s (Apache-2.0). Fine-tuned for task and skill sufficiency and converted to FP16. Tokenizer unchanged.\n' "$repo" >"$dir/NOTICE"
chmod 644 "$dir/model.safetensors"
tar -C dist/generalist -cf - --sort=name --mtime=@0 --owner=0 --group=0 "$name-final" | gzip -1n >"dist/$name-final.tar.gz"
