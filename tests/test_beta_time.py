import pytest

torch = pytest.importorskip("torch")


def test_local_conditionals():
    from sudoku_flm.beta_time import beta_times

    torch.manual_seed(21)
    u = torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0])
    t = beta_times(u, 24000)
    assert t.shape == (5, 24000)
    assert torch.isfinite(t).all() and t.min() == 0 and t.max() == 1
    torch.testing.assert_close(t.mean(1), u, atol=0.005, rtol=0)
    var = u * (1 - u)
    torch.testing.assert_close(t.var(1), var.square() / (1 + var), atol=0.002, rtol=0)
    assert (t[0] == 0).all() and (t[-1] == 1).all()
