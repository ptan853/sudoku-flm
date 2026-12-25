"""Select the registered geometry and reuse the frozen train/eval loops."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path("experiments/rope-v1").resolve()))
from run import GridFLM, train  # noqa: E402
from blank import BlankFLM  # noqa: E402
from sudoku_flm import final_eval  # noqa: E402

if __name__ == "__main__":
    stage, variant, difficulty, *opts = sys.argv[1:]
    module = {"train": train, "eval": final_eval}[stage]
    cls, name = {"R": (GridFLM, "rope-v1"), "K": (BlankFLM, "rope-blank")}[variant]
    sys.argv[1:] = ["--run", name, "--difficulty", difficulty, *opts]
    with patch.object(module, "SudokuFLM", cls):
        module.main()
