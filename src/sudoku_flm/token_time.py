"""Tokenwise FLM on the reference noncausal DiT. No changes to upstream files."""

import torch
from torch.nn import functional as F


def digits(device):
    idx = torch.arange(180, device=device)
    return (idx >= 91) & (idx % 10 != 0)


def heads(net, x, times):
    from models.dit import apply_rotary_pos_emb, _sdpa_full, modulate_fused

    b, n = times.shape
    h = net.vocab_embed(x)
    c = F.silu(net.sigma_map(times.reshape(-1))).reshape(b, n, -1)
    rotary = net.rotary_emb(h)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        for block in net.blocks:
            a, s, g, u, v, w = block.adaLN_modulation(c).chunk(6, dim=-1)
            qkv = block.attn_qkv(modulate_fused(block.norm1(h), a, s))
            qkv = qkv.reshape(b, n, 3, block.n_heads, -1)
            with torch.amp.autocast("cuda", enabled=False):
                qkv = apply_rotary_pos_emb(qkv, *(r.to(qkv.dtype) for r in rotary))
            att = block._attn(qkv, _sdpa_full)
            add = block._get_bias_dropout_scale()
            h = add(block.attn_out(att), None, g, h, block.dropout)
            m = block.mlp(modulate_fused(block.norm2(h), u, v))
            h = add(m, None, w, h, block.dropout)
        final = net.output_layer
        shift, scale = final.adaLN_modulation(c).chunk(2, -1)
        h = modulate_fused(final.norm_final(h), shift, scale)
        logits = final.linear(h)
    if not hasattr(net, "correctness"):
        return logits.float(), None
    # FP32 matters for probabilities approaching 0.999.
    with torch.amp.autocast("cuda", enabled=False):
        confidence = net.correctness(h.detach().float()).squeeze(-1)
    return logits.float(), confidence


def losses(logits, confidence, ids):
    idx = digits(ids.device)
    scores, label = logits[:, idx], ids[:, idx]
    ce = F.cross_entropy(scores.transpose(1, 2), label)
    target = (scores.detach().argmax(-1) == label).float()
    bce = F.binary_cross_entropy_with_logits(confidence[:, idx], target)
    return ce, bce


def advance(gamma, confidence, floor, rho):
    # gamma is the LUT-transformed local time. No inverse lookup is needed
    # until the next model call. Inactive tokens remain exactly at one.
    fraction = (rho / (1 - confidence).clamp_min(1e-8)).clamp_max(1)
    proposal = torch.where(fraction >= 1, 1.0, gamma + fraction * (1 - gamma))
    return torch.maximum(proposal, floor).clamp_max(1)


def interpolate(table, t):
    u = t.clamp(0, 1) * (len(table) - 1)
    k = u.long().clamp_max(len(table) - 2)
    return torch.lerp(table[k], table[k + 1], u - k)


def lookup(model):
    import numpy as np

    axis = np.linspace(0, 1, 65537)

    def sample(f):
        a = np.clip(f(axis), 0, 1)
        a[0], a[-1] = 0.0, 1.0
        return torch.as_tensor(a, dtype=torch.float32)

    model.register_buffer("forward_lut", sample(model.lut_a2g), persistent=False)
    model.register_buffer("reverse_lut", sample(model.lut_g2a), persistent=False)


class TokenSampler:
    def __init__(self, euler, mode="head", rho=0.001):
        self.euler, self.mode, self.rho = euler, mode, rho
        self.observe = None

    def init_state(self, model, num_samples, **kw):
        state = self.euler.init_state(model, num_samples, **kw)
        prefix = kw["prefix_tokens"]
        fixed = torch.cat([prefix, prefix[:, 1:90]], 1)
        mask = digits(prefix.device).expand_as(fixed)
        state.gamma = (~mask).float()
        state.times = state.gamma.clone()
        state.finish = torch.zeros_like(fixed)
        state.xt = torch.where(mask[..., None], state.xt, F.one_hot(fixed, 12).float())
        state.grid = interpolate(model.forward_lut, state.t_vals)
        return state

    def step(self, model, state):
        logits, head = heads(model.backbone, state.xt, state.times)
        p = logits.softmax(-1)
        conf, choice = p.max(-1)
        score = head.sigmoid() if head is not None else None
        if self.mode == "head" and score is None:
            raise ValueError("Head scheduling requires a correctness head")
        if self.mode not in ("sync", "head", "max"):
            raise ValueError(self.mode)
        old = state.gamma
        step = state.step_idx + 1
        floor = state.grid[step]
        if self.mode == "sync":
            new = torch.maximum(old, floor)
        else:
            new = advance(old, score if self.mode == "head" else conf, floor, self.rho)
        just = (old < 1) & (new >= 1)
        if self.observe:
            self.observe(step, old, just, choice, score, conf)
        state.finish.masked_fill_(just, step)
        delta = ((new - old) / (1 - old + 1e-5)).unsqueeze(-1)
        mixed = state.xt + delta * (p - state.xt)
        state.xt = torch.where(just[..., None], F.one_hot(choice, 12).float(), mixed)
        state.gamma = new
        state.times = torch.where(new >= 1, 1.0, interpolate(model.reverse_lut, new))
        state.nfe += 1
        state.step_idx = step
        state.done = step == len(state.t_vals) - 1
        if state.done:
            state.xt = state.xt.argmax(-1)
        return state

    def metadata(self, state):
        return self.euler.metadata(state)
