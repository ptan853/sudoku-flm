"""CPU smoke test only. No validation data, Lightning, EMA or benchmark claims."""

from contextlib import nullcontext
import json
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import ModuleType
from unittest.mock import patch

import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from .board import Layout, exact_match, validate
from .upstream import REVISION, UPSTREAM


def rotary(qkv, cos, sin):
    # FlashAttention's non-interleaved RoPE convention.
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]

    def rotate(x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

    q, k, v = qkv.unbind(2)
    return torch.stack((rotate(q), rotate(k), v), 2)


def load_cpu():
    # Only the RoPE operator is required on the softcap=0 SDPA path.
    flash = ModuleType("flash_attn")
    flash.layers = ModuleType("flash_attn.layers")
    flash.layers.rotary = ModuleType("flash_attn.layers.rotary")
    flash.layers.rotary.apply_rotary_emb_qkv_ = rotary
    # utils is used by unrelated spherical models and samplers.
    modules = {
        m.__name__: m
        for m in (flash, flash.layers, flash.layers.rotary, ModuleType("utils"))
    }
    # Keep transitive torch imports cached (dispatcher registrations are global).
    old = {k: sys.modules.get(k) for k in modules}
    sys.modules.update(modules)
    try:
        with patch.object(sys, "path", [str(UPSTREAM.resolve()), *sys.path]):
            import flm_utils
            from models.flm_dit import FLMDIT
            from samplers import FLMEulerSampler
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return FLMDIT, FLMEulerSampler, flm_utils


class Probe:
    vocab_size = Layout.vocab_size
    num_tokens = Layout.prompt_len + Layout.seq_len
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        model, sampler, self.flow = load_cpu()
        config = UPSTREAM / "configs"
        self.cfg = OmegaConf.create(
            {
                k: OmegaConf.load(config / name)
                for k, name in {
                    "model": "model/tiny-flm.yaml",
                    "algo": "algo/flm.yaml",
                    "sampler": "sampler/flm_euler.yaml",
                }.items()
            }
        )
        if self.cfg.model.softcap != 0:
            raise ValueError("Only SDPA supported")
        self.net = model(self.cfg, self.vocab_size)
        self.lut, _ = self.flow.build_luts(self.vocab_size)
        self.sampler = sampler(
            use_float64=self.cfg.sampler.use_float64,
            temperature=self.cfg.sampler.temperature,
        )

    def _alpha_t_to_gamma(self, t):
        return self.flow.alpha_to_gamma(t, self.lut)

    def forward(self, *, xt, sigma, context=None):
        # Upstream forces bf16 autocast, which is not supported on this Mac.
        with patch.object(torch.amp, "autocast", lambda *args, **kwargs: nullcontext()):
            logits = self.net(None, xt, sigma.flatten(), context)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        return logits.log_softmax(-1)

    def update(self, ids):
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-4, weight_decay=0)
        target = F.one_hot(ids, self.vocab_size).float()
        t = torch.rand(len(ids))
        gamma = self._alpha_t_to_gamma(t)[:, None, None]
        xt = gamma * target + (1 - gamma) * torch.randn_like(target)
        n = Layout.prompt_len
        xt[:, :n] = target[:, :n]
        logp = self.forward(xt=xt, sigma=t)
        loss = F.nll_loss(logp[:, n:].flatten(0, 1), ids[:, n:].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 1.0, error_if_nonfinite=True
        )
        if norm.item() == 0:
            raise ValueError("Zero gradient")
        before = self.net.output_layer.state_dict()
        before = {k: v.clone() for k, v in before.items()}
        opt.step()
        if all(
            torch.equal(before[k], v)
            for k, v in self.net.output_layer.state_dict().items()
        ):
            raise ValueError("Output layer did not update")
        return loss.item()

    @torch.no_grad()
    def sample(self, ids):
        self.net.eval()
        n = Layout.prompt_len
        state = self.sampler.init_state(
            self,
            len(ids),
            num_steps=180,
            prefix_tokens=ids[:, :n],
            prefix_lengths=torch.full((len(ids),), n),
        )
        for _ in range(180):
            state = self.sampler.step(self, state)
            if not state.done and not torch.equal(
                state.xt[:, :n].argmax(-1), ids[:, :n]
            ):
                raise ValueError("Prompt changed")
        if not state.done or state.nfe != 180:
            raise ValueError("Unexpected number of forward passes")
        return sum(
            exact_match(a, b)
            for a, b in zip(state.xt[:, n:].tolist(), ids[:, n:].tolist())
        )


def batch(split):
    path = Path("data/smoke/hard") / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        validate(row["input_ids"], row["attention_mask"])
    return torch.tensor([row["input_ids"] for row in rows])


def main():
    rev = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != REVISION:
        raise ValueError("Unexpected submodule revision")
    torch.set_num_threads(4)
    torch.manual_seed(1)
    train, dev = batch("train"), batch("dev")
    model = Probe()
    start = perf_counter()
    loss = model.update(train)
    elapsed = perf_counter() - start
    print(f"CPU update OK, loss={loss:.5f}", flush=True)
    start = perf_counter()
    correct = model.sample(dev)
    result = dict(
        kind="smoke_only",
        revision=rev,
        device="cpu",
        precision="fp32",
        torch=torch.__version__,
        python=platform.python_version(),
        seed=1,
        parameters=sum(p.numel() for p in model.net.parameters()),
        train_examples=len(train),
        updates=1,
        loss=loss,
        update_seconds=elapsed,
        steps=180,
        dev_examples=len(dev),
        dev_correct=correct,
        sampling_seconds=perf_counter() - start,
        gpu_hours=0,
    )
    path = Path("outputs/probe.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
