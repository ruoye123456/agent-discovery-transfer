"""Frozen MiniLM encoding. Fixed batches keep dynamic quantization reproducible."""

import os
import time
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1].parent / "cache" / "qa"


def init(directory=CACHE):
    global session, tokenizer
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    spec = json.loads((directory / "tokenizer.json").read_text())
    spec["truncation"]["max_length"] = 80
    spec["padding"]["strategy"] = "BatchLongest"
    tokenizer = Tokenizer.from_str(json.dumps(spec)).compile()


def encode(strings):
    batch = tokenizer.encode_batch(strings)
    ids = np.array([x.ids for x in batch], dtype="int64")
    mask = np.array([x.attention_mask for x in batch], dtype="int64")
    a = session.run(
        None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
    )[0]
    pooled = (a * mask[..., None].astype("f")).sum(1)
    return pooled / np.maximum(1e-8, np.linalg.norm(pooled, axis=1, keepdims=True))


def main():
    from discovery.experiments.data import TASKS, load

    start = time.time()
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("QA_WORKERS", "10")), initializer=init
    ) as pool:
        for task in TASKS:
            examples = load(task)
            batches = ([r["question"]] + [t + " . " + v for t, v in r["context"]] for r in examples)
            outs = []
            for j, v in enumerate(pool.map(encode, batches, chunksize=4)):
                outs.append(v)
                if j % 500 == 0:
                    print(task, j, round(time.time() - start, 1))
            np.save(CACHE / (task + ".dense.npy"), np.stack(outs))


if __name__ == "__main__":
    main()
