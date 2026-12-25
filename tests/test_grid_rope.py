import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.grid_rope import GridRotary, coordinates  # noqa: E402
from sudoku_flm.probe import rotary  # noqa: E402


def test_layout():
    pos = coordinates()
    assert pos.shape == (180, 3)
    assert torch.unique(pos, dim=0).shape[0] == 180
    assert pos[0].tolist() == [9, 9, 0]
    assert pos[90].tolist() == [9, 9, 1]
    for plane in (0, 1):
        for i in range(89):
            assert pos[plane * 90 + i + 1].tolist() == [i // 10, i % 10, plane]


def test_axis_separation():
    module = GridRotary()
    assert sum(x.numel() for x in module.parameters()) == 0
    c, s = module(torch.empty(2, 180, 512))
    assert c.shape == s.shape == (1, 180, 3, 1, 64)
    assert c[:, :, 2].eq(1).all() and s[:, :, 2].eq(0).all()
    assert torch.equal(s[..., :32], s[..., 32:])
    angles = torch.atan2(s[0, :, 0, 0, :32], c[0, :, 0, 0, :32])
    assert torch.equal(angles[1:90, 0::3], angles[91:, 0::3])
    assert torch.equal(angles[1:90, 1::3], angles[91:, 1::3])
    assert torch.all(angles[91:, 2::3] > 0)
    assert angles[2, 0::3].eq(0).all() and angles[11, 1::3].eq(0).all()
    # Position 102 is row 1, column 1 in the answer plane.
    torch.testing.assert_close(
        angles[102], 1 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
    )
    for i in range(32):
        phase = coordinates()[:, i % 3].float() * (10000 ** (-i / 32))
        torch.testing.assert_close(s[0, :, 0, 0, i], phase.sin(), atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        module(torch.empty(1, 89, 512))


def test_noninterleaved_relative_attention():
    c, s = GridRotary()(torch.empty(1, 180, 512))
    inputs = torch.randn(
        (1, 1, 3, 1, 64), generator=torch.Generator().manual_seed(12)
    ).expand(1, 180, 3, 1, 64)
    q, k, v = rotary(inputs, c[0, :, 0, 0, :32], s[0, :, 0, 0, :32]).unbind(2)
    torch.testing.assert_close(v, inputs[:, :, 2])
    score = lambda i, j: (q[:, i] * k[:, j]).sum()  # noqa: E731
    torch.testing.assert_close(score(1, 12), score(36, 47), atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(score(1, 91), score(89, 179), atol=3e-6, rtol=1e-5)
    assert not torch.isclose(score(1, 1), score(1, 91))


def test_shared_grid():
    grid = GridRotary(axes=2)
    c, s = grid(torch.empty(1, 180, 512))
    for table in (c, s):
        assert torch.equal(table[:, :90], table[:, 90:])
    assert s[:, :, 2].eq(0).all() and c[:, :, 2].eq(1).all()
    for j in range(32):
        angle = coordinates()[:, j % 2].float() * 10000 ** (-j / 32)
        torch.testing.assert_close(s[0, :, 0, 0, j], angle.sin(), atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        GridRotary(axes=1)
