"""Single text question only. Retain the upstream tokenizer, slot parsing and calibration."""

import torch


class Graph:
    def __init__(self, model):
        self.model = model
        self.plans = {}
        assert model.engine.attention == "set"

    def compute(self, ids, length, pos):
        # For one question, state and all question tokens can attend to all
        # real keys in global layers. Local layers remain causal.
        net = self.model.model.language_model
        col = torch.arange(ids.shape[1], device=ids.device)
        valid = col[None, :] < length
        delta = col[:, None] - col[None, :]
        local = (delta >= 0) & (delta < net.config.sliding_window)
        masks = {
            "conv": valid.long(),
            "full_attention": valid[:, None, None, :],
            "sliding_attention": local[None, None, :, :],
        }
        out = net(
            input_ids=ids, attention_mask=masks, use_cache=False
        ).last_hidden_state
        z = self.model.get_output_embeddings()(out[0].index_select(0, pos)).float()
        return z - torch.logsumexp(z, dim=-1, keepdim=True)

    def capture(self, buf, count):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            args = (buf[: -count - 1][None, :], buf[-count - 1], buf[-count:])
            for _ in range(3):
                self.compute(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.compute(*args)
        torch.cuda.current_stream().wait_stream(stream)
        return buf, graph, result

    def __call__(self, seqs, batch, slots, pointer):
        assert len(batch) == 1 and pointer is None
        seq = seqs[batch[0]]
        assert len(seq[5]) == 1 and not seq[6]
        ids = seq[2]
        width = next(w for w in (128, 192, 256, 384, 512) if w >= len(ids))
        pad = self.model.engine.tokenizer.pad_token_id
        cpu = torch.tensor(
            ids + [pad] * (width - len(ids)) + [len(ids)] + [s[3] for s in slots]
        )
        key = (width, len(slots))
        if key not in self.plans:
            self.plans[key] = self.capture(cpu.cuda(), len(slots))
        buf, graph, result = self.plans[key]
        buf.copy_(cpu)
        graph.replay()
        return result, None
