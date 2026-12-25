from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.blank import BlankSampler, blank_mask  # noqa: E402
from sudoku_flm.probe import load_cpu  # noqa: E402


def test_blank_projection():
    prefix = torch.zeros(2, 91, dtype=torch.long)
    prefix[:, [0, 90]] = 11
    prefix[:, 10:90:10] = 10
    prefix[0, 1] = 7
    prefix[1, 2] = 4
    active = blank_mask(prefix)
    assert active.sum(1).tolist() == [80, 80]
    assert not active[:, :91].any()
    assert active[:, 91:93].tolist() == [[False, True], [True, False]]
    _, euler, _ = load_cpu()
    sampler = BlankSampler(euler())
    model = SimpleNamespace(
        vocab_size=12,
        num_tokens=180,
        device="cpu",
        dtype=torch.float32,
        _alpha_t_to_gamma=lambda x: x,
        forward=lambda xt, **kw: torch.zeros_like(xt).log_softmax(-1),
    )
    state = sampler.init_state(
        model,
        2,
        num_steps=3,
        prefix_tokens=prefix,
        prefix_lengths=torch.tensor([91, 91]),
    )
    fixed = torch.cat((prefix, prefix[:, 1:90]), dim=1)
    for step in range(3):
        assert torch.equal(
            state.xt[~active], torch.nn.functional.one_hot(fixed[~active], 12).float()
        )
        state = sampler.step(model, state)
    assert state.done and state.nfe == 3
    assert torch.equal(state.xt[~active], fixed[~active])
    assert state.xt[active].eq(0).all()
