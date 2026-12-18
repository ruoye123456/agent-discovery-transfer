"""Zero-shot provider-blind Go comparison on previously unscored pairs."""

import http.client
import json
import time
from concurrent.futures import ThreadPoolExecutor

from decision.generalist.data import ROOT, examples
from decision.go import call


def run(model, split="blind"):
    client = http.client.HTTPSConnection("opencode.ai", timeout=30)
    target = (
        ROOT
        / "results"
        / (model + ("" if split == "blind" else "-" + split) + ".jsonl")
    )
    done = len(target.read_text().splitlines()) if target.exists() else 0
    for i, (qid, y, state) in enumerate(examples(split)):
        if i < done:
            continue
        for retry in range(4):
            try:
                p, ms = call(client, model, state)
                break
            except (ValueError, KeyError, OSError, http.client.HTTPException) as e:
                client.close()
                print(model, i, str(e)[:180], flush=True)
                if retry == 3 or "403" in str(e):
                    raise
                time.sleep(2**retry)
        with target.open("a") as stream:
            print(
                json.dumps({"id": qid, "y": y, "p": p, "ms": ms, "retries": retry}),
                file=stream,
            )


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        import sys
        from functools import partial

        list(
            pool.map(
                partial(run, split=sys.argv[1] if len(sys.argv) > 1 else "blind"),
                ["gemini-decision-1", "gemini-decision-2"],
            )
        )
