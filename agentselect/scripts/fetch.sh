#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
curl -fL --retry 3 'https://drive.usercontent.google.com/download?id=1YyuE6GLp_p73PGE5emAmPrnpSrRVlpxi&export=download&confirm=t' -o Dataset.zip
echo '1769f61e512bc279631c6ca8eeacdbe6dd08fe4a3ec0988b2f7c11db09cf7eaf  Dataset.zip' | sha256sum -c -
unzip -o Dataset.zip 'Dataset/PartII/*' Dataset/tools.jsonl Dataset/README.md
for part in agents questions Tools rankings; do
    mkdir -p "Dataset/mule/$part"
    curl -fLsS --retry 3 "https://raw.githubusercontent.com/Ancientshi/AgentSelect/dca236cc58277f325fe7b4626a24cd142919e34e/other/MuleRun_Section9.1/MuleRun_Dataset/$part/merge.json" -o "Dataset/mule/$part/merge.json"
done
sha256sum -c agentselect/research/mule.sha256
