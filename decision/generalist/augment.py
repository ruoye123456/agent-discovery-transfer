"""Fresh matched replacements and token-level targets for skill relevance."""

import random
from collections import defaultdict

import numpy as np

from decision.data import load
from decision.generalist.data import WORK, clean, plain, read
from decision.generalist.inputs import Inputs


def main():
    rng = random.Random(2831)
    enc = Inputs("cache/mini")
    docs = load("docs")
    rows = {r["id"]: r for r in load("ref") + load("train")}
    held = load("test") + load("dev")
    labels = [docs, {t: plain(s) for t, s in docs.items()}]
    norm = [{t: clean(s) for t, s in f.items()} for f in labels]

    def keys(p):
        return [tuple(sorted(f[t] for t in p)) for f in norm]

    banned = {k for r in held for panel in r["pair"] + [r["gold"]] for k in keys(panel)}
    train = [rows[r["id"]] for r in read("train")]
    pool = sorted({t for r in train for t in r["gold"]})
    similar = defaultdict(list)
    for t in pool:
        similar[t.split("&&")[0]].append(t)

    def tokens(text):
        return enc.tok.encode(text, add_special_tokens=False).ids

    lookups = [{t: tokens(f[t]) for t in pool} for f in labels]
    tasks = [tokens(r["task"]) for r in train]
    for epoch in range(3):
        out = np.zeros((len(train), 2, 224), dtype=np.int32)
        # Relevance labels are used only for auxiliary supervision during training.
        mask = np.full_like(out, -1, dtype=np.int8)
        for i, r in enumerate(train):
            gold = set(r["gold"])
            drop = rng.choice(r["gold"])
            near = [t for t in similar[drop.split("&&")[0]] if t not in gold]
            mode = int(rng.random() < 0.45)
            label = labels[mode]
            for _ in range(20):
                swap = rng.choice(near if near and rng.random() < 0.68 else pool)
                if swap in gold or norm[mode][swap] == norm[mode][drop]:
                    continue
                extra = set()
                if rng.random() < 0.25:
                    extra = {rng.choice(pool)} - gold - {swap}
                pos = gold | extra
                neg = (pos - {drop}) | {swap}
                if not banned.intersection(keys(pos) + keys(neg)):
                    break
            else:
                continue
            for y, panel in enumerate((neg, pos)):
                team = sorted(panel, key=lambda t: (label[t], t))
                ids = enc.pack(tasks[i], [lookups[mode][t] for t in team])
                out[i, y, : len(ids)] = ids
                sep = np.flatnonzero(out[i, y] == 102)[1:]
                if len(sep) == len(team):
                    mask[i, y, sep] = [int(t in gold) for t in team]
        keep = out[:, 0, 0] != 0
        print(epoch, keep.sum(), flush=True)
        np.save(WORK / f"aug{epoch}.npy", out[keep])
        np.save(WORK / f"aux{epoch}.npy", mask[keep])


if __name__ == "__main__":
    main()
