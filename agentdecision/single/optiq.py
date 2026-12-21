"""PyTorch, text-only, one-noul interpretation of MLX OptiQ 0.9's joint schema head.

Uses original HF tensors. No claim of native MLX numerical parity or Mac speed.
"""

import hashlib
import json

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from .hybrid import QUESTION, backbone
from .teachers import CACHE

FOLDER = CACHE / "mlx"


class Routing(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(512)
        self.memory_norm = nn.LayerNorm(512)
        self.attention = nn.MultiheadAttention(512, 8, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(512)
        self.feedforward = nn.Sequential(
            nn.Linear(512, 2048), nn.GELU(), nn.Identity(), nn.Linear(2048, 512)
        )

    def forward(self, x, mem, mask):
        k = self.memory_norm(mem)
        x = (
            x
            + self.attention(
                self.query_norm(x), k, k, key_padding_mask=mask, need_weights=False
            )[0]
        )
        return x + self.feedforward(self.feedforward_norm(x))


class Schema(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(1024)
        for prefix in (
            "memory",
            "question",
            "option_question",
            "option_context",
            "option_lexical",
            "global",
        ):
            setattr(self, prefix + "_projection", nn.Linear(1024, 512, bias=False))
        self.type_embedding = nn.Embedding(3, 512)
        self.evidence_layers = nn.ModuleList([Routing() for _ in range(2)])
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    512,
                    8,
                    2048,
                    0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(4)
            ]
        )
        self.residual_scorer = nn.Sequential(
            nn.Linear(2048, 512), nn.GELU(), nn.Identity(), nn.Linear(512, 1)
        )
        for k in ("option_summary_norm", "option_norm", "field_norm"):
            setattr(self, k, nn.LayerNorm(512))
        for k in ("prior_logit_scale", "joint_logit_scale", "residual_gate"):
            self.register_buffer(k, torch.zeros(()))
        self.load_state_dict(load_file(FOLDER / "joint_head.safetensors"), strict=True)

    def forward(self, h, mask, spans, lex):
        h = self.hidden_norm(h.float())
        mem = self.memory_projection(h)
        batch = torch.arange(h.shape[0], device=h.device)[:, None]
        sizes = (~mask).sum(1)[:, None]
        last = h[batch, sizes - 1]
        q, a, b = [h[batch, sizes + indices].mean(1, keepdim=True) for indices in spans]
        candidates = (
            self.option_context_projection(torch.cat([a, b], 1))
            + self.option_question_projection(q)
            + self.option_lexical_projection(lex)
        )
        for layer in self.evidence_layers:
            candidates = layer(candidates, mem, mask)
        key = self.question_projection(q)
        w = (key * candidates).sum(-1, keepdim=True).div(512**0.5).softmax(1)
        x = (
            key
            + self.option_summary_norm((w * candidates).sum(1, keepdim=True))
            + self.global_projection(last)
            + self.type_embedding.weight[0]
        )
        for layer in self.layers:
            x = layer(x, mem, memory_key_padding_mask=mask)
        opt = self.option_norm(candidates)
        rep = self.field_norm(x).expand_as(opt)
        prior = F.cosine_similarity(
            lex, q + last, dim=-1
        ) * self.prior_logit_scale.exp().clamp_max(100)
        residual = self.residual_scorer(
            torch.cat([rep, opt, rep * opt, (rep - opt).abs()], -1)
        ).squeeze(-1)
        score = F.cosine_similarity(
            rep, opt, dim=-1
        ) * self.joint_logit_scale.exp().clamp_max(100)
        z = prior + self.residual_gate.sigmoid() * (residual + score)
        return z[:, 0] - z[:, 1]


class Optiq(nn.Module):
    arch = "optiq"
    modern = False

    def __init__(self):
        super().__init__()
        for name, expected in [
            (
                "adapters",
                "7ad3e00365ba2ecf6ebf560f2addd040c7c266c5a80224680dad186a9a3df0a0",
            ),
            (
                "joint_head",
                "2ab2666452878491c63daedef5eb5e11f098954099a80cf71e7ac0257e5fc08e",
            ),
        ]:
            with (FOLDER / (name + ".safetensors")).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected
        self.net = backbone("mlx")
        matrices = load_file(FOLDER / "adapters.safetensors")
        assert len(matrices) == 300
        for key, a in matrices.items():
            if key.endswith(".lora_a"):
                linear = self.net.get_submodule(
                    key.removeprefix("language_model.model.").removesuffix(".lora_a")
                )
                b = matrices[key[:-1] + "b"]
                w = linear.weight
                w.copy_(w.float() + (a @ b).T.to(w.device))
        self.head = Schema().cuda().eval()
        self.temp = json.loads((FOLDER / "decision_config.json").read_text())[
            "temperature"
        ][0]
        self.tok = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.prefix = self.ids(
            "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n"
        )
        suffix = self.ids("\n\nSCHEMA FIELDS:\n") + self.ids(
            "\nFIELD 1\nID: complete\nTYPE: noul\nINSTRUCTION: "
        )
        bounds = []

        def span(text):
            ids = self.ids(text)
            bounds.append((len(suffix), len(suffix) + len(ids)))
            suffix.extend(ids)

        span(QUESTION)
        suffix += self.ids("\nALLOWED OPTIONS:\n")
        for i, (label, answer) in enumerate([("true", "yes"), ("false", "no")], 1):
            suffix += self.ids(f"OPTION {i}: ")
            span(
                json.dumps(
                    {
                        "description": f"The proposition is {label} or the answer is {answer}.",
                        "option_id": label,
                    },
                    separators=(",", ":"),
                )
            )
            suffix += self.ids("\n")
        suffix += self.ids("END FIELD\n") + self.ids(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
        )
        self.suffix = suffix
        self.spans = [
            torch.arange(a - len(suffix), b - len(suffix), device="cuda")
            for a, b in bounds
        ]
        self.lex = torch.stack(
            [
                self.net.embed_tokens(torch.tensor(suffix[a:b], device="cuda"))
                .float()
                .mean(0)
                for a, b in bounds[1:]
            ]
        )

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode(self, q, skills):
        text = (
            "Task: "
            + q
            + "\nTeam skills:\n"
            + "\n".join("- " + s for s in sorted(set(skills)))
        )
        return self.prefix + self.ids(text) + self.suffix

    def forward(self, x):
        h = self.net(input_ids=x.clamp_min(0), use_cache=False).last_hidden_state
        with torch.autocast("cuda", enabled=False):
            return self.head(h, x.eq(-1), self.spans, self.lex) / self.temp
