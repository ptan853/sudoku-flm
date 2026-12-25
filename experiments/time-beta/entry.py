"""Hard-only development run. The config, optimizer and monitoring use the original trainer."""

from unittest.mock import patch
import torch
from torch.nn import functional as F
from sudoku_flm import train
from sudoku_flm.beta_time import beta_times
from sudoku_flm.grid_rope import GridRotary
from sudoku_flm.token_time import (
    TokenSampler,
    digits,
    heads,
    interpolate,
    lookup,
    losses,
)


class TokenFLM(train.SudokuFLM):
    def __init__(self, cfg, batches):
        super().__init__(cfg, batches)
        assert cfg.model.softcap == 0 and cfg.algo.cap_value is None
        self.backbone.rotary_emb = GridRotary()
        self.backbone.correctness = torch.nn.Linear(512, 1)
        self._prepare_ema()
        lookup(self)
        self.sampler = TokenSampler(self.sampler)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val, gradient_clip_algorithm
    ):
        head = self.backbone.correctness
        other = [
            p
            for n, p in self.backbone.named_parameters()
            if not n.startswith("correctness.")
        ]
        for group in (other, head.parameters()):
            torch.nn.utils.clip_grad_norm_(
                group, gradient_clip_val, error_if_nonfinite=True
            )

    def loss_for(self, ids, accum=None):
        clean = F.one_hot(ids, 12).float()
        u = torch.rand(len(ids), device=ids.device)
        t = beta_times(u, ids.shape[1])
        t.masked_fill_(~digits(ids.device), 1.0)
        gamma = interpolate(self.forward_lut, t).unsqueeze(-1)
        x = gamma * clean + (1 - gamma) * torch.randn_like(clean)
        ce, bce = losses(*heads(self.backbone, x, t), ids)
        if accum is not None and self.global_step % 100 == 0 and accum == 0:
            print(
                f"components {self.global_step} ce={ce.detach().item():.6g} bce={bce.detach().item():.6g}",
                flush=True,
            )
        return ce + bce


if __name__ == "__main__":
    with patch.object(train, "SudokuFLM", TokenFLM):
        train.main()
