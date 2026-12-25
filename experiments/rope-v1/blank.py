"""Three-axis FLM, with corruption and loss restricted to puzzle blanks."""

import sys
from pathlib import Path
from unittest.mock import patch

from run import GridFLM, train
from sudoku_flm.blank import BlankSampler, blank_mask


class BlankFLM(GridFLM):
    def __init__(self, cfg, batches):
        super().__init__(cfg, batches)
        self.sampler = BlankSampler(self.sampler)

    def loss_for(self, ids, accum=None):
        return self._loss(
            ids,
            blank_mask(ids[:, :91]),
            current_accumulation_step=accum,
            train_mode=accum is not None,
        ).loss


if __name__ == "__main__":
    if sys.argv[1:] == ["--dev"]:
        sys.path.insert(0, str(Path("experiments/count-v1").resolve()))
        from eval_dev import evaluate
        from archive import archive, export

        if not Path("outputs/count-v1/K.json").exists():
            evaluate("K", "0", run_name="rope-blank", model_type=BlankFLM)
        export.mkdir(exist_ok=True)
        archive("K", run_name="rope-blank", model_type=BlankFLM)
    else:
        sys.argv.extend(
            [
                "--profile",
                "benchmark",
                "--difficulty",
                "hard",
                "--run",
                "rope-blank",
                "--hourly-cny",
                "2.68",
            ]
        )
        with patch.object(train, "SudokuFLM", BlankFLM):
            train.main()
