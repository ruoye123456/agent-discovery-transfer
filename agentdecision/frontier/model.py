"""One forward pass. Score the two output tokens without vocabulary projection."""

import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

from agentdecision.frontier.data import ROOT, WORK
from agentdecision.training.adapters import attach
from decision.generalist.inputs import Inputs

RULE = (
    "Can the team complete ALL steps using only its listed capabilities? "
    "Allow reasoning and passing results. Match the exact operation, target, direction, destination and format. "
    "Checking, drafting or previewing a change does not execute it. Ignore extra skills. Answer only yes or no."
)
V3 = Path("dist/generalist/modern-final")


class LowRank(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.a = nn.Linear(linear.in_features, 8, bias=False, device="cuda")
        self.b = nn.Linear(8, linear.out_features, bias=False, device="cuda")
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.b(self.a(x)).to(x.dtype)


class Judge(nn.Module):
    def __init__(self, arch, tune=False):
        super().__init__()
        self.arch = arch
        self.modern = arch == "modern"
        folder = V3 if self.modern else WORK / arch
        cls = (
            AutoModelForSequenceClassification if self.modern else AutoModelForCausalLM
        )
        self.net = cls.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        self.offload = arch == "large" and os.getenv("CPU_EMBED") == "1"
        if self.offload:
            for layer in self.net.model.layers:
                layer.cuda()
            self.net.model.rotary_emb.cuda()
            self.net.model.norm.cuda()
        else:
            self.net.cuda()
        self.net.requires_grad_(False)
        if self.modern:
            self.enc = Inputs(folder)
            attach(self.net)
            # Maintain FP32 master parameters on the active branch.
            for p in self.net.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            self.net.load_state_dict(
                load_file(ROOT.parent / "model/update.safetensors"), strict=False
            )
        else:
            self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            self.tok.no_padding()
            self.tok.no_truncation()
            no, yes = [self.tok.token_to_id(w) for w in ("no", "yes")]
            self.register_buffer(
                "direction",
                (
                    self.net.lm_head.weight[yes].float()
                    - self.net.lm_head.weight[no].float()
                )
                .detach()
                .cuda(),
            )
            if tune:
                for layer in self.net.model.layers[-(12 if arch == "small" else 6) :]:
                    for key in ("q_proj", "v_proj", "o_proj"):
                        setattr(
                            layer.self_attn, key, LowRank(getattr(layer.self_attn, key))
                        )

    def encode(self, task, skills):
        if self.modern:
            return self.enc.one(task, skills)
        panel = "\n".join("- " + s for s in sorted(set(skills)))
        if self.arch == "small":
            system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
            user = f"<Instruct>: {RULE}\n<Query>: {task}\n<Document>: {panel}"
            ending = "<think>\n\n</think>\n\n"
        else:
            system = RULE
            user = f"Task: {task}\nAvailable capabilities:\n{panel}\nCan this team complete the task?"
            ending = ""
        ids = self.tok.encode(
            f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{ending}",
            add_special_tokens=False,
        ).ids
        if len(ids) > getattr(self, "max_tokens", 512):
            raise ValueError(f"Input exceeds {getattr(self, 'max_tokens', 512)} tokens")
        return ids

    def forward(self, x, embedding=None):
        if self.modern:
            return (
                self.net(input_ids=x, attention_mask=x.ne(0)).logits.flatten().float()
            )
        # Right padding is causally invisible to every earlier real position.
        idx = x.ne(-1).sum(1) - 1
        if embedding is None and self.offload:
            embedding = self.net.model.embed_tokens(x.cpu().clamp_min(0)).cuda()
        inputs = (
            {"inputs_embeds": embedding}
            if embedding is not None
            else {"input_ids": x.clamp_min(0)}
        )
        h = self.net.model(**inputs, use_cache=False).last_hidden_state
        last = h[torch.arange(len(x), device=x.device), idx]
        return (last.float() * self.direction).sum(-1)
