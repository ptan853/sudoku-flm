import json
import pytest

from sudoku_flm.board import Layout, exact_match
from sudoku_flm.dataset import DIFFICULTIES, prepare, check, settings
from sudoku_flm.upstream import generator


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_official_splits(tmp_path, difficulty):
    cfg = settings("smoke")
    folder = tmp_path / difficulty
    prepare(folder, cfg, difficulty)
    check(folder, cfg, difficulty)
    reference = generator()(4, 2, difficulty, 42, Layout)
    for name, split in reference.items():
        rows = [
            json.loads(line)
            for line in (folder / f"{name}.jsonl").read_text().splitlines()
        ]
        assert [row["input_ids"] for row in rows] == split["input_ids"]
        assert [row["attention_mask"] for row in rows] == split["attention_mask"]
    with pytest.raises(FileExistsError):
        prepare(folder, cfg, difficulty)


def test_duplicate_and_corruption(tmp_path):
    folder = tmp_path / "easy"
    cfg = settings("smoke")
    prepare(folder, cfg, "easy")
    dev = folder / "dev.jsonl"
    original = dev.read_text()
    dev.write_bytes((folder / "validation.jsonl").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        check(folder, cfg, "easy")
    dev.write_text(" " + original)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        check(folder, cfg, "easy")


def test_metric_includes_separators():
    answer = generator()(1, 0, "easy", 42, Layout)["train"]["input_ids"][0][91:]
    assert exact_match(answer, answer)
    changed = answer.copy()
    changed[9] = 0
    assert not exact_match(changed, answer)
    with pytest.raises(ValueError):
        exact_match(answer[:81], answer)


def test_reject_changed_source(tmp_path):
    (tmp_path / "sudoku_generator.py").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected upstream"):
        generator(tmp_path)


def test_benchmark_settings():
    cfg = settings("benchmark")
    assert (cfg["train"], cfg["validation"], cfg["seed"]) == (48000, 2000, 42)
    assert cfg["dev_seed"] > 55042


def test_windows_checkout(tmp_path):
    from sudoku_flm.upstream import UPSTREAM

    source = (UPSTREAM / "sudoku_generator.py").read_text()
    (tmp_path / "sudoku_generator.py").write_text(source, newline="\r\n")
    assert callable(generator(tmp_path))
