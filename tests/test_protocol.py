from pathlib import Path
import tomllib

from sudoku_flm.dataset import DIFFICULTIES, settings
from sudoku_flm.upstream import REVISION, UPSTREAM


def test_task_protocol():
    config = tomllib.loads(Path("configs/benchmark.toml").read_text())
    rules = config["protocol"]
    assert rules["difficulties"] == list(DIFFICULTIES)
    assert rules["updates_per_model"] == 20000
    assert rules["effective_batch"] == 256
    assert rules["sampling_steps"] == 180
    assert rules["generations_per_puzzle"] == 1
    assert rules["metric"] == "exact_match_89"
    assert rules["model_selection_split"] == "dev"
    assert rules["final_split"] == "validation"
    assert config["baseline"]["revision"] == REVISION
    assert settings("benchmark")[rules["final_split"]] == 2000
    train = (UPSTREAM / "scripts/train/sudoku/flm.sh").read_text()
    evaluate = (UPSTREAM / "scripts/sample/sudoku/flm.sh").read_text()
    assert "trainer.max_steps=20_000" in train
    assert "loader.global_batch_size=256" in train
    assert 'STEPS="${STEPS:-180}"' in evaluate
