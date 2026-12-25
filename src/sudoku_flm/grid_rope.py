"""Row, column and puzzle/answer rotations for the 180-position FLM."""

import torch
from torch import nn


def coordinates():
    # Each half contains a BOS, 81 digits and 8 row delimiters.
    i = torch.arange(180)
    offset = i % 90 - 1
    row = torch.where(offset < 0, 9, offset // 10)
    return torch.stack([row, offset % 10, i // 90], dim=-1)


class GridRotary(nn.Module):
    """Interleave axes across frequencies; rotate channel pairs (j, j+32)."""

    def __init__(self, head_dim=64, *, axes=3):
        super().__init__()
        if head_dim != 64:
            raise ValueError("This layout assumes a 64-dimensional head")
        if axes not in (2, 3):
            raise ValueError("Use two shared axes or three axes with plane")
        j = torch.arange(32)
        inv_freq = 1.0 / (10000.0 ** (j.float() / 32))
        # Keep the baseline frequency table, change only the position per pair.
        angles = coordinates()[:, j % axes].float() * inv_freq
        # Q and K share the rotation. V is unchanged, as in upstream Rotary.
        angles = angles.repeat(1, 2)
        packed = torch.stack([angles, angles, torch.zeros_like(angles)], 1)[
            None, :, :, None, :
        ]
        self.register_buffer("grid_cos", packed.cos())
        self.register_buffer("grid_sin", packed.sin())

    def forward(self, x, seq_dim=1):
        if x.shape[seq_dim] != 180:
            raise ValueError("Expected both complete 90-token halves")
        return self.grid_cos, self.grid_sin
