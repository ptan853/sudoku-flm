import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("verify", Path("verify.py"))
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def test_score_requires_order_and_separators():
    answer = [1] * 89
    answer[9] = 10
    row = {"prediction": answer.copy(), "index": 0}
    assert verify.score([row], [answer]) == 1
    row["prediction"][9] = 1
    assert verify.score([row], [answer]) == 0
    row["index"] = 1
    with pytest.raises(ValueError):
        verify.score([row], [answer])
    with pytest.raises(ValueError):
        verify.score([], [answer])


def test_readme_matches_frozen_results():
    expected = verify.expected_counts()
    assert len(expected) == 15
    lines = Path("README.md").read_text().splitlines()
    for d in ("easy", "medium", "hard"):
        (row,) = [line for line in lines if line.startswith(f"| {d.title()} |")]
        cells = [c.strip().strip("*") for c in row.split("|")[1:-1]]
        baseline, improved = (expected[d, k] for k in ("repro-v1", "time-max"))
        assert cells[2:] == [
            f"{baseline / 20:.2f}%",
            f"{improved / 20:.2f}%",
            f"{(improved - baseline) / 20:+.2f} 个百分点",
        ]
