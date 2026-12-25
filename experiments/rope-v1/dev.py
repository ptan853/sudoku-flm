"""Use the same dev sampling loop with the grid-aware model and CE only."""

import sys
from pathlib import Path

from run import GridFLM, SharedFLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "count-v1"))
from eval_dev import evaluate  # noqa: E402

if __name__ == "__main__":
    if sys.argv[1:] == ["--shared"]:
        from archive import archive, export

        if not Path("outputs/count-v1/S.json").exists():
            evaluate("S", "0", run_name="rope-shared", model_type=SharedFLM)
        export.mkdir(exist_ok=True)
        archive("S", run_name="rope-shared", model_type=SharedFLM)
    elif not sys.argv[1:]:
        evaluate("R", "0", run_name="rope-v1", model_type=GridFLM)
    else:
        raise SystemExit("Expected no arguments or --shared")
