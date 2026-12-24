"""Run a separate CE-only Hard experiment with 3-axis RoPE."""

import sys
from unittest.mock import patch

from sudoku_flm.grid_rope import GridRotary
from sudoku_flm import train


class GridFLM(train.SudokuFLM):
    def __init__(self, cfg, batches):
        super().__init__(cfg, batches)
        self.backbone.rotary_emb = GridRotary(
            cfg.model.hidden_size // cfg.model.n_heads
        )


if __name__ == "__main__":
    sys.argv.extend(
        [
            "--profile",
            "benchmark",
            "--difficulty",
            "hard",
            "--run",
            "rope-v1",
            "--hourly-cny",
            "2.68",
        ]
    )
    with patch.object(train, "SudokuFLM", GridFLM):
        train.main()
