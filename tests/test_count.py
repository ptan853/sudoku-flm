import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.count import count_loss  # noqa: E402


def sample():
    board = torch.tensor(
        [[(3 * r + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)]
    )
    answer = torch.cat([board, torch.full((9, 1), 10)], 1).flatten()[:-1]
    logits = torch.nn.functional.one_hot(answer, 12).float().unsqueeze(0)
    return answer.unsqueeze(0), logits


def test_count_and_clue_gradient():
    clues, pred = sample()
    assert count_loss(pred, clues, "A").item() == 0
    pred[0, 0] = pred[0, 1]
    assert count_loss(pred, clues, "A").item() == pytest.approx(6 / 243)
    assert count_loss(pred, clues, "B").item() == 0
    clues[0, 1] = 0
    pred[0, 1] = pred[0, 2]
    grad = torch.autograd.grad(count_loss(pred.requires_grad_(), clues, "B"), pred)[0]
    assert grad[0, 1].abs().sum() > 0 and grad[0, 0].abs().sum() == 0
    assert grad[0, 9::10].abs().sum() == 0


def test_no_renormalization_or_separator_leak():
    clues, pred = sample()
    pred[:, 9::10] = 0
    pred[0, 0] = 0
    pred[0, 0, 0] = 1
    clues.zero_()
    for method in ("A", "B"):
        assert count_loss(pred, clues, method).item() == pytest.approx(3 / 243)


def test_boxes():
    clues, pred = sample()
    idx = [i for i in range(89) if i % 10 != 9]
    latin = torch.tensor([[(r + c) % 9 + 1 for c in range(9)] for r in range(9)])
    pred[0, idx] = torch.nn.functional.one_hot(latin.flatten(), 12).float()
    assert count_loss(pred, clues, "A").item() == pytest.approx(9 * 10 / 243)
