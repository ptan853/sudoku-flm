"""TTCD-style sampling of local alpha coordinates before the Sudoku FLM LUT."""

import torch


def beta_times(global_time, length):
    if global_time.ndim != 1:
        raise ValueError("One global time per board is required")
    u = global_time.float()[:, None]
    # Endpoints have measure zero under U(0,1). Handle them explicitly in FP32.
    eps = torch.finfo(u.dtype).eps
    safe = u.clamp(eps, 1 - eps)
    dist = torch.distributions.Beta(
        (1 - safe).reciprocal(), safe.reciprocal(), validate_args=False
    )
    draws = dist.sample((length,)).squeeze(-1).T.contiguous()
    return torch.where((u == 0) | (u == 1), u, draws)
