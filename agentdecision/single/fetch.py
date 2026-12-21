"""Fetch pinned data files only. Existing verified downloads are reusable."""

import hashlib
import subprocess
import sys
from pathlib import Path

from .hybrid import SHA
from .teachers import CACHE


def download(
    folder: Path, repo: str, revision: str, source: str, name=None, digest=None
):
    path = folder / (name or source)
    if not path.is_file():
        tmp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                f"https://huggingface.co/{repo}/resolve/{revision}/{source}",
                "--output",
                str(tmp),
            ],
            check=True,
        )
    else:
        tmp = path
    if digest:
        with tmp.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Incorrect SHA-256 for {tmp}")
    if tmp != path:
        tmp.replace(path)


def fetch(arch):
    if arch not in ("kev", "chinese"):
        raise ValueError("Expected chinese or kev")
    folder = CACHE / arch
    folder.mkdir(exist_ok=True, parents=True)
    if arch == "chinese":
        repo = "quincyqiang/chinese-decision-0.8b"
        rev = "f40e4bbdc96fda656221d156a5c7fd9c6788090c"
        for key in ("config.json", "tokenizer.json"):
            download(folder, repo, rev, key)
        download(folder, repo, rev, "model.safetensors", "text.safetensors", SHA[arch])
    else:
        repo = "Qwen/Qwen3.5-0.8B-Base"
        rev = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
        download(folder, repo, rev, "config.json")
        download(
            folder,
            repo,
            rev,
            "model.safetensors-00001-of-00001.safetensors",
            "text.safetensors",
            SHA[arch],
        )
        for key in ("tokenizer.json", "head.pt", "adapter_model.safetensors"):
            download(
                folder,
                "jaredpalmer/kev-0.8b",
                "bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
                key,
            )


if __name__ == "__main__":
    fetch(sys.argv[1])
