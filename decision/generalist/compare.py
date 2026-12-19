"""Go comparison on frozen pairs. HTTPS stays end-to-end through HTTP CONNECT."""

import argparse
import http.client
import json
import time
from concurrent.futures import ThreadPoolExecutor

from decision.generalist.data import ROOT, examples
from decision.go import GEMINI, MODELS, call, connect

SPLITS = ("confirm", "shared", "blind", "external", "challenges")


def run(model, split):
    if split == "shared" and model in GEMINI:
        raise ValueError(
            "Shared Gemini results are stored under decision/results. Use decision.go to regenerate those."
        )
    target = (
        ROOT
        / "results"
        / (model + ("" if split == "blind" else "-" + split) + ".jsonl")
    )
    samples = examples(split)
    saved = (
        list(map(json.loads, target.read_text().splitlines()))
        if target.exists()
        else []
    )
    if [(r["id"], r["y"]) for r in saved] != [
        (k, y) for k, y, _ in samples[: len(saved)]
    ]:
        raise ValueError(f"Input mismatch for {target}")
    client = connect()
    try:
        with target.open("a") as stream:
            for i, (qid, y, state) in enumerate(samples[len(saved) :], len(saved)):
                for retry in range(5):
                    try:
                        p, ms = call(client, model, state)
                        break
                    except (
                        ValueError,
                        KeyError,
                        OSError,
                        http.client.HTTPException,
                    ) as e:
                        client.close()
                        code = (
                            e.args[0] if isinstance(e, ValueError) and e.args else None
                        )
                        print(
                            model,
                            split,
                            i,
                            type(e).__name__,
                            code if isinstance(code, int) else "",
                            flush=True,
                        )
                        if retry == 4 or code in (400, 401, 403):
                            raise
                        time.sleep((5 if code == 429 else 1) * 2**retry)
                print(
                    json.dumps({"id": qid, "y": y, "p": p, "ms": ms, "retries": retry}),
                    file=stream,
                    flush=True,
                )
    finally:
        client.close()
    print(model, split, len(samples), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", choices=SPLITS, nargs="+")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=GEMINI)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=3)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(run, m, s)
            for s in dict.fromkeys(args.splits)
            for m in dict.fromkeys(args.models)
        ]
        for job in futures:
            job.result()
