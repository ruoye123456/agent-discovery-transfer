#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p cache/qa
cd cache/qa
get_split() {
    curl -fLsS --retry 3 "https://huggingface.co/datasets/$1/resolve/$2/$3" -o "$4"
}
get_split dgslibisey/MuSiQue c8f4f8c9465fb69d31a8eae894c3fd509c4ca321 musique_ans_v1.0_dev.jsonl music.jsonl &
a=$!
get_split voidful/2WikiMultihopQA 16852fde9d85cba158cf7e6517e7a3f9415a28c0 dev.json wiki-data.json &
b=$!
get_split hotpotqa/hotpot_qa 1908d6afbbead072334abe2965f91bd2709910ab distractor/validation-00000-of-00001.parquet hot.parquet &
c=$!
wait "$a"; wait "$b"; wait "$c"
model=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fLsS --retry 3 "$model/tokenizer.json" -o tokenizer.json
curl -fLsS --retry 3 "$model/onnx/model_quint8_avx2.onnx" -o model.onnx
sha256sum -c ../../discovery/research/data.sha256
