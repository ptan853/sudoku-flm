import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.count import count_loss  # noqa: E402
from sudoku_flm.pair import pair_objective  # noqa: E402


def test_pair_matches_explicit_pairs_and_gradients():
    generator = torch.Generator().manual_seed(17)
    p = torch.randn(2, 89, 12, generator=generator).softmax(-1).requires_grad_()
    ids = torch.zeros((2, 89), dtype=torch.long)
    idx = torch.tensor([i for i in range(89) if i % 10 != 9]).reshape(9, 9)
    groups = torch.cat(
        [idx, idx.T, idx.reshape(3, 3, 3, 3).transpose(1, 2).reshape(9, 9)]
    )
    a, b = torch.triu_indices(9, 9, 1)
    ref = (
        2
        * (p[:, groups[:, a], 1:10] * p[:, groups[:, b], 1:10]).sum((1, 2, 3)).mean()
        / 243
    )
    actual = pair_objective(p, ids, "P")
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(
        torch.autograd.grad(actual, p)[0], torch.autograd.grad(ref, p)[0]
    )
    torch.testing.assert_close(
        pair_objective(p, ids, "M"), (ref + count_loss(p, ids, "A")) / 2
    )


def test_uniform_and_valid():
    x = torch.zeros(1, 89, 12)
    x[:, :, 1:10] = 1 / 9
    torch.testing.assert_close(pair_objective(x, None, "P"), torch.tensor(8 / 9))
    x.zero_()
    for r in range(9):
        for c in range(9):
            x[0, 10 * r + c, (3 * r + r // 3 + c) % 9 + 1] = 1
    assert abs(pair_objective(x, None, "P")) < 1e-6
    assert abs(pair_objective(x, None, "M")) < 1e-6
