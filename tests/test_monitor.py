import csv
from unittest.mock import Mock

from sudoku_flm.board import Layout
from sudoku_flm.monitor import score, record
from sudoku_flm.upstream import generator


def test_board_metrics():
    row = generator()(1, 0, "easy", 42, Layout)["train"]["input_ids"][0]
    answer = row[91:]
    assert score([row], [answer])["dev/exact_match"] == 1
    wrong = answer.copy()
    wrong[9] = 0
    result = score([row], [wrong])
    assert result["dev/cell_accuracy"] == 1
    assert result["dev/valid_rate"] == result["dev/exact_match"] == 0
    blank = row[1:90].index(0)
    wrong = answer.copy()
    wrong[blank] = 11
    result = score([row], [wrong])
    assert result["dev/cell_accuracy"] == 1 - 1 / 41
    assert result["dev/avg_errors"] == result["dev/clue_consistency"] == 1
    changed = [3 - t if t in (1, 2) else t for t in answer]
    result = score([row], [changed])
    assert result["dev/valid_rate"] == 1 and result["dev/clue_consistency"] < 1


def test_append_csv_and_flush(tmp_path):
    writer = Mock()
    record(tmp_path, writer, 1, {"train/loss": 2.5})
    record(tmp_path, writer, 2, {"train/loss": 2.4, "dev/exact_match": 0.5})
    rows = list(csv.DictReader((tmp_path / "metrics.csv").read_text().splitlines()))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert rows[0]["dev/exact_match"] == "" and rows[1]["dev/exact_match"] == "0.5"
    writer.add_scalar.assert_called_with("dev/exact_match", 0.5, 2)
    assert writer.flush.call_count == 2
