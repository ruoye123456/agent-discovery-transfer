"""Fine-tune a joint text encoder on matched single-skill substitutions."""

import math
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from decision.generalist.data import WORK
from decision.generalist.service import forward


def batches(arr, size, shuffle):
    lens = (arr != 0).sum(-1).max(-1)
    order = np.argsort(lens + np.random.rand(len(lens)) * 8 if shuffle else lens)
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for ids in groups:
        n = int((lens[ids].max() + 7) // 8 * 8)
        yield (
            ids,
            torch.as_tensor(
                arr[ids, :, :n].reshape(-1, n), device="cuda", dtype=torch.long
            ),
        )


@torch.no_grad()
def predict(net, data, mini):
    net.eval()
    out = np.zeros((len(data), 2))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ids, x in batches(data, 64, False):
            out[ids] = forward(net, x, mini).view(-1, 2).cpu().numpy()
    return out


def train(name):
    torch.manual_seed(37)
    np.random.seed(37)
    random.seed(37)
    extra = name == "joint"
    mini = name != "modern"
    base = "mini" if mini else "modern"

    def load(split):
        return np.load(WORK / (base + "-" + split + ".npy"))

    network = AutoModelForSequenceClassification.from_pretrained(
        WORK / "mini" if extra else "cache/" + name,
        num_labels=1,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda()
    data, plain = load("train"), load("adapt")
    dev = np.concatenate([load("valid"), load("valid-plain")])
    bs = 48 if mini else 32
    epochs = 3 if extra else 2 if mini else 1
    lr = 1.5e-5 if extra else 3e-5 if mini else 2e-5
    opt = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0.01, fused=True)
    if extra:
        aux = torch.nn.Linear(network.config.hidden_size, 1).cuda()
        opt.add_param_group({"params": aux.parameters()})
    best = 0
    step = 0
    total = math.ceil(len(data) / bs) * epochs
    start = time.monotonic()
    for epoch in range(epochs):
        if epoch == 0:
            mask = np.random.rand(len(data)) < 0.42
        else:
            mask = ~mask
        mix = np.where(mask[:, None, None], plain, data)
        if extra:
            mix = np.load(WORK / f"aug{epoch}.npy")
            targets = np.load(WORK / f"aux{epoch}.npy")
        for ids, x in batches(mix, bs, True):
            step += 1
            rate = lr * min(1, step / (0.07 * total), 1.12 - step / total)
            opt.param_groups[0]["lr"] = rate
            network.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if extra:
                    n = x.shape[1]
                    target = torch.as_tensor(
                        targets[ids, :, :n].reshape(-1, n), device=x.device
                    ).float()
                    typ = (x.eq(102).cumsum(1) - x.eq(102).long()).clamp(max=1)
                    out = network.bert(
                        input_ids=x, attention_mask=x.ne(0), token_type_ids=typ
                    )
                    z = network.classifier(network.dropout(out.pooler_output)).float()
                    token = aux(out.last_hidden_state).squeeze(-1).float()
                    agreement = F.binary_cross_entropy_with_logits(
                        token, target.clamp(min=0), reduction="none"
                    )
                    penalty = (agreement * (target >= 0)).sum() / (
                        target >= 0
                    ).sum().clamp(min=1)
                else:
                    z = forward(network, x, mini)
                neg, pos = z.reshape(-1, 2).unbind(1)
                loss = (
                    F.softplus(neg) + F.softplus(-pos) + 0.5 * F.softplus(neg - pos)
                ).mean()
                if extra:
                    loss = loss + 0.75 * penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            opt.step()
            if step % 100 == 0 or step == 10:
                print(
                    step,
                    total,
                    round(time.monotonic() - start, 2),
                    loss.item(),
                    flush=True,
                )
            if step % 400 == 0 or step == total or step == 200:
                scores = predict(network, dev, mini)
                t = max(
                    np.arange(-2.0, 2.01, 0.05),
                    key=lambda v: (((scores >= v) == [0, 1]).mean(), -abs(v)),
                )
                correct = (scores >= t) == [0, 1]
                print(
                    "dev",
                    step,
                    t,
                    correct.mean(),
                    correct[:512].mean(),
                    correct[512:].mean(),
                    flush=True,
                )
                if correct.mean() > best:
                    best = correct.mean()
                    network.save_pretrained(WORK / name)
                    np.savez(
                        WORK / name / "selection.npz",
                        threshold=t,
                        step=step,
                        scores=scores,
                    )
    print("finished", name, time.monotonic() - start, best)


if __name__ == "__main__":
    train(sys.argv[1])
