#!/usr/bin/env bash
# Run from the repository root. Fetch only the chosen weights.
set -euo pipefail
name=${1:-modern}
mkdir -p dist/generalist
base=https://github.com/ruoye123456/agent-discovery-transfer/releases/download/skill-judge-v2.0.0
file="$name-final.tar.gz"
case "$name" in
    modern)
        mkdir -p dist/parts
        for i in {00..16}; do
            echo "$base/$file.part$i"
        done | xargs -n1 -P4 curl -fsSL --retry 4 --output-dir dist/parts -O
        cat dist/parts/"$file".part{00..16} >"dist/$file"
        ;;
    joint)
        curl -fsSL --retry 4 "$base/$file" -o "dist/$file"
        ;;
    *) echo "Expected modern or joint" >&2; exit 2 ;;
esac
grep " dist/$file$" decision/generalist/bundles.sha256 | sha256sum --check -
tar -xzf "dist/$file" -C dist/generalist
