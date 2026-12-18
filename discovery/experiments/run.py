"""Offline experiment cache. Only the scorer reads the support set."""

import os
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from discovery.experiments.data import TASKS, load, CACHE, OUT
from discovery.inference.engine import features, execute


def item(args):
    question, context, z = args
    feat, parts = features(question, context, z)
    path, masks = execute(parts)
    return feat, np.r_[np.int32(0), masks], path


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(max_workers=int(os.getenv("QA_WORKERS", 8))) as pool:
        for task in sys.argv[1:] or TASKS:
            rows = load(task)
            emb = np.load(CACHE / (task + ".dense.npy"))
            for r, z in zip(rows, emb, strict=True):
                order = sorted(
                    range(len(r["context"])),
                    key=lambda i: hashlib.sha256(
                        (
                            r["question"] + "|" + r["context"][i][0] + "|" + r["context"][i][1]
                        ).encode()
                    ).digest(),
                )
                r["context"] = [r["context"][i] for i in order]
                r["gold"] = [order.index(i) for i in r["gold"]]
                z[1:] = z[1:][order]
            inputs = ((v["question"], v["context"], z) for v, z in zip(rows, emb, strict=True))
            x, states, path = map(np.stack, zip(*pool.map(item, inputs, chunksize=16)))
            gold = np.array([sum(1 << k for k in r["gold"]) for r in rows], dtype="i")
            np.savez(CACHE / (task + ".npz"), x=x, states=states, gold=gold)
            np.savez_compressed(
                OUT / (task + ".npz"), states=states, gold=gold, path=path.astype("uint8")
            )
            print(task, x.shape, flush=True)
