"""Optional external dense retrieval. Store only candidate ranks."""

from pathlib import Path
from agentselect.retrieval.mule import external
from agentselect.data.rewrite import call
import numpy as np
from sklearn.preprocessing import normalize

docs, b, text, y, fold, ids, edited = external()
strings = docs + text.tolist()
vectors = []
for start in range(0, len(strings), 64):
    path = Path(f"cache/dense{start}.npy")
    if not path.exists():
        result = call(
            "embeddings", dict(model="text-embedding-3-small", input=strings[start : start + 64])
        )
        np.save(path, [r["embedding"] for r in sorted(result["data"], key=lambda v: v["index"])])
    vectors.extend(np.load(path))
    print("embedded", len(vectors))
z = normalize(np.array(vectors))
scores = z[len(docs) :] @ z[: len(docs)].T
rank = 1 + np.sum(scores > scores[np.arange(len(y)), y, None], axis=1)
np.savez_compressed("agentselect/results/dense.npz", ids=ids, rank=rank)
