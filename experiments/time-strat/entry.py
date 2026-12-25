"""Single classification head, stratified local times, maximum-probability scheduling."""

import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
from sudoku_flm import train, final_eval
from sudoku_flm.stratified import stratified_times
from sudoku_flm.grid_rope import GridRotary
from sudoku_flm.token_time import TokenSampler, digits, heads, interpolate, lookup


class MaxFLM(train.SudokuFLM):
    def __init__(self, cfg, batches):
        super().__init__(cfg, batches)
        assert cfg.model.softcap == 0 and cfg.algo.cap_value is None
        self.backbone.rotary_emb = GridRotary()
        self._prepare_ema()
        lookup(self)
        self.sampler = TokenSampler(self.sampler, mode="max", rho=0.001)

    def loss_for(self, ids, accum=None):
        mask = digits(ids.device)
        t = stratified_times(ids)
        gamma = interpolate(self.forward_lut, t).unsqueeze(-1)
        clean = F.one_hot(ids, 12).float()
        x = gamma * clean + (1 - gamma) * torch.randn_like(clean)
        logits, _ = heads(self.backbone, x, t)
        return F.cross_entropy(logits[:, mask].transpose(1, 2), ids[:, mask])


if __name__ == "__main__":
    stage = sys.argv.pop(1)
    module = {"train": train, "eval": final_eval}[stage]
    sys.argv.extend(["--run", "time-strat"])
    with patch.object(module, "SudokuFLM", MaxFLM):
        module.main()
