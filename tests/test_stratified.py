import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.stratified import stratified_times  # noqa: E402
from sudoku_flm.token_time import digits  # noqa: E402


def test_independent_columns():
    torch.manual_seed(42)
    ids = torch.zeros((256, 180), dtype=torch.long)
    t = stratified_times(ids)
    mask = digits("cpu")
    assert (t[:, ~mask] == 1).all()
    ranks = (t[:, mask] * 256).long()
    assert torch.equal(ranks.sort(0).values, torch.arange(256)[:, None].expand(-1, 81))
    assert ranks.unique(dim=1).size(1) == 81
    assert (t != stratified_times(ids)).any()
