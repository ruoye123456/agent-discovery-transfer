import numpy as np
from tokenizers import Tokenizer


class Inputs:
    def __init__(self, folder):
        self.tok = Tokenizer.from_file(str(folder) + "/tokenizer.json")
        self.tok.no_padding()
        self.tok.no_truncation()
        self.cls, self.sep = (
            [101, 102] if self.tok.token_to_id("[CLS]") == 101 else [50281, 50282]
        )

    def pack(self, q, panel, limit=224):
        # Preserve every skill boundary even for long teams.
        n = len(panel)
        left = limit - 2 - n
        q = q[: min(96, left // 2)]
        left -= len(q)
        room = [0] * n
        for i in sorted(range(n), key=lambda j: len(panel[j])):
            room[i] = min(len(panel[i]), left // n)
            left -= room[i]
            n -= 1
        ids = [self.cls, *q, self.sep]
        for p, k in zip(panel, room):
            ids.extend(p[:k])
            ids.append(self.sep)
        return ids

    def one(self, task, skills, limit=224):
        q, *panel = self.tok.encode_batch(
            [task, *sorted(set(skills))], add_special_tokens=False
        )
        return self.pack(q.ids, [p.ids for p in panel], limit)


if __name__ == "__main__":
    import sys

    from decision.generalist.data import WORK, read

    name = sys.argv[1]
    enc = Inputs("cache/" + name)
    print(name, enc.cls, enc.sep, flush=True)
    for split in ("valid", "valid-plain", "train", "adapt", "test", "blind", "shared"):
        rows = read(split)
        values = sorted(
            {v for r in rows for v in [r["task"], *r["skills"][0], *r["skills"][1]]}
        )
        mapping = {}
        for i in range(0, len(values), 4096):
            chunk = values[i : i + 4096]
            mapping.update(
                zip(
                    chunk,
                    [
                        x.ids
                        for x in enc.tok.encode_batch(chunk, add_special_tokens=False)
                    ],
                )
            )
        out = np.zeros((len(rows), 2, 224), dtype=np.int32)
        for i, r in enumerate(rows):
            for y, p in enumerate(r["skills"]):
                ids = enc.pack(mapping[r["task"]], [mapping[t] for t in sorted(set(p))])
                out[i, y, : len(ids)] = ids
        np.save(WORK / (name + "-" + split + ".npy"), out)
        print(split, len(rows), flush=True)
