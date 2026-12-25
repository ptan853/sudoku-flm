import pytest
from sudoku_flm.error_types import classify


@pytest.mark.parametrize(
    "changes,expected",
    [((), "digits_ok"), ((0,), "given_only"), ((1,), "blank_only"), ((0, 1), "both")],
)
@pytest.mark.parametrize("sep", [True, False])
def test_digit_errors(changes, expected, sep):
    truth = ([1] * 9 + [10]) * 8 + [1] * 9
    puzzle = truth.copy()
    puzzle[1] = 0
    pred = truth.copy()
    for i in changes:
        pred[i] = 10
    if sep:
        pred[9] = 2
    assert classify(puzzle, truth, pred) == (expected, sep)


def test_inclusive_totals_and_format_only():
    from sudoku_flm.error_types import summarize

    truth = ([1] * 9 + [10]) * 8 + [1] * 9
    puzzle = truth.copy()
    puzzle[1] = 0
    ids = [11] + puzzle + [11] + truth
    predictions = []
    for indices in [(0,), (1,), (0, 1), (9,), ()]:
        p = truth.copy()
        for i in indices:
            p[i] = 2
        predictions.append(p)
    stats = summarize([ids] * 5, predictions)
    assert stats["correct"] == 1 and stats["digits_ok"] == 2
    assert stats["given_wrong"] == stats["blank_wrong"] == 2
    assert stats["both"] == stats["separator_errors"] == 1
    assert stats["wrong_given_cells_pct"] == 0.5
    assert stats["wrong_blank_cells_pct"] == 40
