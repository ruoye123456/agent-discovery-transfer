"""Cross-catalog tests, with agent-disjoint external neighborhoods."""

import json
from collections import defaultdict
import numpy as np
from agentselect.retrieval.local import CACHE, generate
from sklearn.preprocessing import MultiLabelBinarizer
from agentselect.retrieval.experiment import split


def external():
    def read(name):
        with open(f"Dataset/mule/{name}/merge.json") as f:
            return json.load(f)

    a, tools = read("agents"), read("Tools")
    sets = [x["T"]["tools"] for x in a.values()]
    docs = [" ".join(t + " " + tools[t]["description"] for t in ts) for ts in sets]
    b = MultiLabelBinarizer(sparse_output=True).fit_transform(sets).astype("f")
    q, r = read("questions"), read("rankings")["rankings"]
    norm = {i: " ".join(v["input"].lower().split()) for i, v in q.items()}
    groups = defaultdict(list)
    for i, t in norm.items():
        groups[t].append(i)
    ids = [keys[0] for keys in groups.values() if len({r[i][0] for i in keys}) == 1]
    rewrites = json.load(open("agentselect/results/rewrites.json"))
    paired = [i for i in ids if i in rewrites]
    text = np.array([norm[i] for i in ids] + [rewrites[i].lower() for i in paired])
    index = {name: i for i, name in enumerate(a)}
    y = np.array([index[r[i][0]] for i in ids + paired])
    fold = np.array([split(r[i][0]) % 5 for i in ids + paired])
    return docs, b, text, y, fold, np.array(ids + paired), np.arange(len(y)) >= len(ids)


if __name__ == "__main__":
    docs, b, text, y, fold, ids, edited = external()
    print("retained, rewritten", sum(~edited), sum(edited))
    out = []
    for k in range(5):
        tr = (fold != k) & ~edited
        ev = fold == k
        assert not set(y[tr]) & set(y[ev])
        assert not set(text[tr]) & set(text[ev])
        cand, x = generate(docs, b, text[tr], y[tr], text[ev])
        out.append((np.where(ev)[0], cand, x))
    order, cand, x = map(np.concatenate, zip(*out))
    inv = np.argsort(order)
    np.savez(CACHE / "mule.npz", cand=cand[inv], x=x[inv], ids=ids, y=y, edited=edited)
