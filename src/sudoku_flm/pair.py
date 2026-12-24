"""Per-group pair overlap and a fixed equal mix with Count A."""

import torch


def pair_objective(prob, puzzle, mode):
    if mode not in ("P", "M"):
        raise ValueError("P = Pair, M = Count/Pair mixture")
    if prob.ndim != 3 or prob.shape[1:] != (89, 12):
        raise ValueError("Expected [batch,89,12]")
    # Match Count A. All positions use predictions; keep full-vocabulary scaling.
    digits = prob[:, :, 1:10].float()
    p = torch.cat(
        (digits[:, :80].reshape(-1, 8, 10, 9)[:, :, :9], digits[:, 80:].unsqueeze(1)), 1
    )
    boxes = p.reshape(-1, 3, 3, 3, 3, 9).sum((2, 4)).reshape(-1, 9, 9)
    totals = torch.stack((p.sum(2), p.sum(1), boxes), 1)
    # (sum_i p_id)^2 - sum_i p_id^2 = 2 sum_{i<j} p_id*p_jd.
    # Every cell occurs in three groups. Pairs in two groups count twice.
    pair = totals.square().mean() - p.square().sum((1, 2, 3)).mean() / 81
    if mode == "P":
        return pair
    return 0.5 * (pair + (totals - 1).square().mean())
