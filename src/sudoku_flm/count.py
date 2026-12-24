"""Count constraints for the answer suffix, without changing the sampler."""

import torch


def count_loss(prob, puzzle, mode):
    """Mean squared error across 27 groups × 9 digits and the batch.

    prob contains the 89 answer-token probabilities over the full vocabulary.
    puzzle is the clean 89-token prompt grid (0 for blank, 10 for separator).
    Only B substitutes the given digits, only for this auxiliary term.
    """
    if prob.ndim != 3 or prob.shape[1:] != (89, 12) or puzzle.shape != prob.shape[:2]:
        raise ValueError("Expected [batch,89,12] and [batch,89]")
    if mode not in ("A", "B"):
        raise ValueError("Expected A or B")

    # Drop the eight separators. No normalization over the digit subset.
    def cells(x):
        return torch.cat(
            (x[:, :80].unflatten(1, (8, 10))[:, :, :9], x[:, 80:].unsqueeze(1)), 1
        )

    p = cells(prob[:, :, 1:10]).float()
    if mode == "B":
        clue = cells(puzzle).unsqueeze(-1)
        fixed = (clue == torch.arange(1, 10, device=prob.device)).float()
        p = torch.where(clue > 0, fixed, p)
    boxes = p.reshape(-1, 3, 3, 3, 3, 9).sum((2, 4)).reshape(-1, 9, 9)
    counts = torch.stack((p.sum(2), p.sum(1), boxes), 1)
    return (counts - 1).square().mean()
