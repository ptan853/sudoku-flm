"""Run a separate CE-only Hard experiment with 2- or 3-axis RoPE."""

import sys
from unittest.mock import patch

from sudoku_flm.grid_rope import GridRotary
from sudoku_flm import train


class GridFLM(train.SudokuFLM):
    axes = 3

    def __init__(self, cfg, batches):
        super().__init__(cfg, batches)
        self.backbone.rotary_emb = GridRotary(
            cfg.model.hidden_size // cfg.model.n_heads, axes=self.axes
        )


class SharedFLM(GridFLM):
    axes = 2


if __name__ == "__main__":
    shared = "--shared" in sys.argv
    if shared:
        sys.argv.remove("--shared")
    sys.argv.extend(
        [
            "--profile",
            "benchmark",
            "--difficulty",
            "hard",
            "--run",
            "rope-shared" if shared else "rope-v1",
            "--hourly-cny",
            "2.68",
        ]
    )
    with patch.object(train, "SudokuFLM", SharedFLM if shared else GridFLM):
        train.main()
