"""Exercise the frozen CPU pipeline even in release archives without .git."""

import hashlib
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_frozen_cpu_pipeline():
    from sudoku_flm import dataset
    from sudoku_flm.probe import Probe

    # The original CLI checks the submodule commit. ZIPs ship its files only.
    manifest = Path("experiments/repro-v1/source.sha256")
    upstream = 0
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith("third_party/s-flm/"):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
            upstream += 1
    assert upstream > 0
    data = dataset.generate(dataset.settings("smoke"), "hard")
    train = torch.tensor(data["train"]["input_ids"])
    dev = torch.tensor(data["dev"]["input_ids"])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, threads))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            model = Probe()
            assert math.isfinite(model.update(train))
            assert 0 <= model.sample(dev) <= len(dev)
    finally:
        torch.set_num_threads(threads)
