"""Pinned upstream inputs. Never import or run upstream tool configurations."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("cache/ad")
DOMAINS = [
    "apibank",
    "appbench",
    "taskbench-daily",
    "taskbench-multimedia",
    "restgpt-spotify",
    "restgpt-tmdb",
    "toolemu",
]
BFCL = ["multiple", "parallel_multiple", "live_multiple", "live_parallel_multiple"]
GH = "https://raw.githubusercontent.com/"
HF = "https://huggingface.co/datasets/"
LIVE = GH + "icip-cas/LiveMCPBench/36a51a1065dda49c1e503b87edf33a1e0b331a74/"
GORILLA = (
    GH
    + "ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/"
)
URL = {
    "agents.parquet": HF
    + "AgentSearch/AgentSearchBench-Agents/resolve/1183a811ba9e942e462444a452827acee0da6209/data/train-00000-of-00001.parquet",
    "single-agent_task_query.parquet": HF
    + "AgentSearch/AgentSearchBench-Tasks/resolve/6af16d94667598b2b8fc329e26cf8d4e8fc75229/single-agent_task_query/validation-00000-of-00001.parquet",
    "all_annotations.json": LIVE + "annotated_data/all_annotations.json",
    "tools.json": LIVE + "tools/LiveMCPTool/tools.json",
    "sgd.zip": "https://codeload.github.com/google-research-datasets/dstc8-schema-guided-dialogue/zip/e852981ae34990f4358979625854259302feaa78",
}
for name in BFCL:
    for sub in ("", "possible_answer/"):
        URL[sub.rstrip("/") + name + ".json"] = (
            GORILLA + sub + "BFCL_v4_" + name + ".json"
        )
for domain in DOMAINS:
    for part in ("queries", "qrels", "corpus"):
        if part == "corpus" and domain != "apibank":
            continue
        URL[f"{domain}-{part}.parquet"] = (
            HF
            + f"mteb/ToolRetrieval/resolve/76d45e560059754e289ea202462865a585679619/{domain}-{part}/test-00000-of-00001.parquet"
        )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    path = DATA / name
    if not path.exists():
        subprocess.run(
            ["curl", "-fLsS", "--retry", "4", URL[name], "-o", str(path) + ".tmp"],
            check=True,
        )
        Path(str(path) + ".tmp").replace(path)
    if digest(path) != checks[name]:
        raise ValueError(f"Unverified input {path}")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    checks = dict(
        line.split()
        for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines()
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, URL))
