"""Standalone text-only Qwen3.5 classifiers. No remote code, generation or KV cache."""

import hashlib
import json

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from agentdecision.frontier.model import LowRank

from .teachers import CACHE

SHA = {
    "mlx": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "chinese": "341307aa5cbc3825db3ab50772a5837ab5945bafd3e23fd2a5afcb015873a18f",
    "kev": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
}
QUESTION = (
    "Can the team perform ALL requested steps using only these skills? "
    "Check the exact action and target. A preview or check cannot execute a change."
)


def backbone(arch):
    folder = CACHE / arch
    file = folder / "text.safetensors"
    with file.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA[arch]:
            raise ValueError("Unexpected model digest")
    cfg = json.loads((folder / "config.json").read_text())
    cfg = Qwen3_5TextConfig.from_dict(cfg.get("text_config", cfg))
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = Qwen3_5TextModel(cfg)
    net.to_empty(device="cpu")
    # Recreate nonpersistent rotary buffers after meta initialization.
    net.rotary_emb = type(net.rotary_emb)(config=cfg)
    prefix = "model.language_model."
    state = {
        k[len(prefix) :]: v for k, v in load_file(file).items() if k.startswith(prefix)
    }
    net.load_state_dict(state, strict=True, assign=True)
    if arch == "kev":
        delta = load_file(folder / "adapter_model.safetensors")
        assert len(delta) == 372
        for k, a in delta.items():
            if k.endswith(".lora_A.weight"):
                b = delta[k.replace(".lora_A.", ".lora_B.")]
                layer = net.get_submodule(
                    k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
                )
                with torch.no_grad():
                    layer.weight.copy_(
                        layer.weight.float() + 2 * (b.float() @ a.float())
                    )
    return net.cuda().requires_grad_(False)


class Hybrid(nn.Module):
    modern = False

    def __init__(self, arch, bi=False, tune=False, depth=5):
        super().__init__()
        self.arch = arch
        self.bi = bi
        base = "chinese" if arch == "compact" else arch
        folder = CACHE / base
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.net = backbone(base)
        if arch == "kev":
            head = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
            assert not head["option_isolation"] and not head["special_embeddings"]
            self.temperature = float(head["temperature"])
            for k, v in head["head"].items():
                self.register_buffer(k.replace(".", "_"), v.float().cuda())
            self.close = self.tok.token_to_id("<|box_end|>")
        else:
            words = ("no", "yes") if arch == "compact" else ("A", "B")
            a, b = [self.tok.token_to_id(c) for c in words]
            w = self.net.embed_tokens.weight
            self.register_buffer(
                "direction", (w[b].float() - w[a].float()) / 1.10813307762146
            )
        if tune:
            for layer in self.net.layers[-depth:]:
                if hasattr(layer, "self_attn"):
                    for k in ("q_proj", "v_proj", "o_proj"):
                        setattr(
                            layer.self_attn, k, LowRank(getattr(layer.self_attn, k))
                        )
                layer.mlp.down_proj = LowRank(layer.mlp.down_proj)

    def encode(self, task, skills):
        state = (
            "Task: "
            + task
            + "\nTeam skills:\n"
            + "\n".join("- " + s for s in sorted(set(skills)))
        )
        if "<|" in state:
            raise ValueError("Reserved delimiter")
        if self.arch == "compact":
            text = (
                "<|im_start|>user\nTeam skills:\n"
                + "\n".join("- " + s for s in sorted(set(skills)))
                + "\nCan these skills complete every operation in the task?\nTask: "
                + task
                + "\nAnswer yes or no.<|im_end|>\n<|im_start|>assistant\n"
            )
        elif self.arch == "kev":
            text = (
                "<|fim_prefix|>"
                + state
                + "<|fim_middle|>"
                + QUESTION
                + "<|box_start|>no<|box_end|><|box_start|>yes<|box_end|><|fim_suffix|>"
            )
        else:
            text = (
                "<|im_start|>user\n待判断的上下文：\n"
                + state
                + "\n\n问题：\n"
                + QUESTION
                + "\n\n候选项：\nA: false — 否\nB: true — 是\n只返回候选项对应的字母。"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if len(ids) > getattr(self, "max_tokens", 512):
            raise ValueError("Input exceeds the configured token limit")
        return ids

    def forward(self, x):
        valid = x.ne(-1)
        # With right padding, recurrent states at real positions see no pads.
        masks = {
            "linear_attention": None,
            "full_attention": valid[:, None, None, :] if self.bi else None,
        }
        h = self.net(
            input_ids=x.clamp_min(0), attention_mask=masks, use_cache=False
        ).last_hidden_state
        batch = torch.arange(len(x), device=x.device)
        last = h[batch, valid.sum(1) - 1].float()
        if self.arch == "kev":
            idx = torch.arange(x.shape[1], device=x.device)
            pos = (x.eq(self.close) * idx).topk(2).values
            diff = h[batch, pos[:, 0]].float() - h[batch, pos[:, 1]].float()
            q = F.linear(last, self.q_weight, self.q_bias)
            k = F.linear(diff, self.k_weight)
            return (q * k).sum(1) / (self.temperature * q.shape[1] ** 0.5)
        return (last * self.direction).sum(1)
