import pytest

torch = pytest.importorskip("torch")
from sudoku_flm.token_time import advance, digits, heads, losses, lookup, interpolate  # noqa: E402
from sudoku_flm.grid_rope import GridRotary  # noqa: E402
from sudoku_flm.probe import Probe  # noqa: E402


def test_time_equivalence_and_detach():
    torch.manual_seed(17)
    p = Probe()
    p.net.rotary_emb = GridRotary()
    p.net.correctness = torch.nn.Linear(512, 1)
    p.net.eval()
    with torch.no_grad():
        for name, param in p.net.named_parameters():
            if "adaLN_modulation" in name or "output_layer.linear" in name:
                param.normal_(0, 0.02)
    x = torch.randn(2, 180, 12)
    times = torch.tensor([0.1, 0.85])
    reference = p.forward(xt=x, sigma=times).detach()
    logits, c = heads(p.net, x, times[:, None].expand(2, 180))
    torch.testing.assert_close(reference, logits.log_softmax(-1), atol=1e-5, rtol=1e-5)
    _, bce = losses(logits, c, torch.randint(12, (2, 180)))
    bce.backward()
    assert p.net.correctness.weight.grad.abs().sum() > 0
    assert all(
        param.grad is None
        for name, param in p.net.named_parameters()
        if not name.startswith("correctness.")
    )


def test_progress_and_lut():
    p = Probe()
    p.net.lut_a2g, p.net.lut_g2a = p.flow.build_luts(12)
    lookup(p.net)
    ts = torch.arange(180) / 180
    gs = interpolate(p.net.forward_lut, ts)
    torch.testing.assert_close(
        interpolate(p.net.reverse_lut, gs), ts, atol=1e-5, rtol=1e-5
    )
    active = digits("cpu")
    assert active.sum() == 81 and not active[:91].any() and not active[100::10].any()
    g = torch.tensor([0.0, 0.6, 1.0, 0.1])
    c = torch.tensor([1.0, 0.998, 0.1, 0.2])
    new = advance(g, c, torch.tensor(0.2), 0.001)
    torch.testing.assert_close(new, torch.tensor([1.0, 0.8, 1.0, 0.2]))
    assert (advance(g, c, torch.tensor(1.0), 0.001) == 1.0).all()


def test_finish_is_absorbing(monkeypatch):
    import sudoku_flm.token_time as tt

    p = Probe()
    p.backbone = p.net
    p.forward_lut = p.reverse_lut = torch.linspace(0.0, 1.0, 101)
    sampler = tt.TokenSampler(p.sampler)
    x = torch.ones((1, 91), dtype=torch.long)
    x[:, 10:90:10] = 10
    state = sampler.init_state(
        p, 1, num_steps=3, prefix_tokens=x, prefix_lengths=torch.tensor([91])
    )

    def fake(net, z, t):
        a = torch.zeros_like(z)
        a[..., 7 if state.step_idx == 0 else 3] = 4.0
        c = torch.zeros_like(t)
        c[:, 91] = 12.0
        return a, c

    monkeypatch.setattr(tt, "heads", fake)
    while not state.done:
        sampler.step(p, state)
    assert state.xt[0, 91:93].tolist() == [7, 3]
    assert state.finish[0, 91:93].tolist() == [1, 3]
    assert torch.equal(state.xt[:, :91], x)
    assert (state.xt[:, 100::10] == 10).all()


def test_max_scheduler_without_auxiliary_head():
    from sudoku_flm.token_time import TokenSampler

    torch.manual_seed(42)
    p = Probe()
    p.backbone = net = p.net
    net.rotary_emb = GridRotary()
    net.correctness = torch.nn.Linear(512, 1)
    net.eval()
    p.forward_lut = p.reverse_lut = torch.linspace(0, 1, 101)
    x = torch.randn(1, 180, 12)
    t = torch.rand(1, 180)
    with torch.no_grad():
        for name, param in net.named_parameters():
            if "adaLN_modulation" in name or "output_layer.linear" in name:
                param.normal_(0, 0.02)
        before, score = heads(net, x, t)
        assert score is not None
        sampler = TokenSampler(p.sampler, mode="max")
        prefix = torch.ones((1, 91), dtype=torch.long)
        prefix[:, 10:90:10] = 10

        def run():
            torch.manual_seed(24)
            state = sampler.init_state(
                p,
                1,
                num_steps=3,
                prefix_tokens=prefix,
                prefix_lengths=torch.tensor([91]),
            )
            while not state.done:
                sampler.step(p, state)
            return state

        dual = run()
        del net.correctness
        after, score = heads(net, x, t)
        assert score is None and torch.equal(before, after)
        single = run()
        assert torch.equal(dual.xt, single.xt)
        assert torch.equal(dual.finish, single.finish)
        assert single.nfe == 3
        assert sum(v.numel() for v in net.parameters()) == 28559116
