"""Use the same dev sampling loop with the grid-aware model and CE only."""

import sys
from pathlib import Path

from run import GridFLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "count-v1"))
from eval_dev import evaluate  # noqa: E402

if __name__ == "__main__":
    evaluate("R", "0", run_name="rope-v1", model_type=GridFLM)
