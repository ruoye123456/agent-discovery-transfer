"""Low-rank attention adapters with a zero initial update."""

from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, linear, rank=8):
        super().__init__()
        self.base = linear
        self.a = nn.Parameter(linear.weight.new_empty(rank, linear.in_features))
        self.b = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        return self.base(x) + 2 * F.linear(F.linear(x, self.a), self.b)


def attach(net):
    net.requires_grad_(False)
    for layer in net.model.layers:
        layer.attn.Wqkv = Adapter(layer.attn.Wqkv)
        layer.attn.Wo = Adapter(layer.attn.Wo)
    net.classifier.requires_grad_(True)


def merge(weights, update):
    result = {}
    for key, v in update.items():
        if key.endswith(".a"):
            name = key[:-1] + "weight"
            result[name] = (
                weights[name].float() + 2 * update[key[:-1] + "b"].float() @ v.float()
            ).half()
        elif not key.endswith(".b"):
            result[key] = v
    return result
