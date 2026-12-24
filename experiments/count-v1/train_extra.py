"""Continue the same Hard comparison using Pair or an equal Count/Pair mix."""

from pathlib import Path
import sys
from unittest.mock import patch

import train_ab
from sudoku_flm.pair import pair_objective
from sudoku_flm import train


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode not in ("P", "M"):
        raise ValueError(mode)
    weight = Path("outputs/count-v1/weight.txt").read_text().strip()
    assert weight == "0.322407"
    train_ab.CountFLM.mode = mode
    train_ab.CountFLM.weight = float(weight)
    sys.argv.extend(
        [
            "--profile",
            "benchmark",
            "--difficulty",
            "hard",
            "--micro-batch",
            "256",
            "--run",
            f"count-v1-{mode}-{weight}",
            "--hourly-cny",
            "2.68",
        ]
    )
    with (
        patch.object(train_ab, "count_loss", pair_objective),
        patch.object(train, "SudokuFLM", train_ab.CountFLM),
        patch.object(train, "Monitor", train_ab.CountMonitor),
    ):
        train.main()
