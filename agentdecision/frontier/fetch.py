"""Download pinned public weights into the ignored cache, checking LFS hashes."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path("cache/front")
REVISIONS = {
    "small": ("Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
    "large": ("Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}


def fetch(name):
    model, rev = REVISIONS[name]
    out = BASE / name
    out.mkdir(parents=True, exist_ok=True)
    query = f"https://huggingface.co/api/models/Qwen/{model}/revision/{rev}?blobs=true"
    meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", query]))

    def download(row):
        f = row["rfilename"]
        if f not in (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "LICENSE",
        ) and not f.endswith(".safetensors"):
            return
        path = out / f
        part = out / (f + ".part")
        if not path.exists():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "-C",
                    "-",
                    f"https://huggingface.co/Qwen/{model}/resolve/{rev}/{f}",
                    "-o",
                    str(part),
                ],
                check=True,
            )
            if row.get("lfs"):
                with part.open("rb") as file:
                    assert (
                        hashlib.file_digest(file, "sha256").hexdigest()
                        == row["lfs"]["sha256"]
                    )
            part.replace(path)
        print(name, f, path.stat().st_size, flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download, meta["siblings"]))


if __name__ == "__main__":
    fetch(sys.argv[1])
