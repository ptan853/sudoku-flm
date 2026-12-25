"""Offline verification for the single-head EMA and inference bundle."""

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from safetensors import safe_open
import torch

from sudoku_flm.grid_rope import GridRotary
from sudoku_flm.probe import load_cpu

root = Path("outputs/time-max")
rec = json.loads((root / "result.json").read_text())
path = Path("checkpoints/time-max/time.safetensors")
for name, receipt in [(path, "time"), (root / "time.tar.gz", "evidence")]:
    with name.open("rb") as f:
        ha = hashlib.file_digest(f, "sha256").hexdigest()
    assert (root / f"{receipt}.sha256").read_text().split() == [ha, name.name]
    if name == path:
        assert ha == rec["ema"]
cls, _, _ = load_cpu()
net = cls(OmegaConf.load("outputs/benchmark/time-max/hard/config.yaml"), 12)
net.rotary_emb = GridRotary()

with safe_open(path, framework="pt", device="cpu") as f:
    assert f.metadata()["source_sha256"] == rec["checkpoint"]
    state = {
        k.removeprefix("backbone."): f.get_tensor(k)
        for k in f.keys()
        if k.startswith("backbone.")
    }
    assert all(torch.isfinite(t).all() for t in state.values())
    net.load_state_dict(state, strict=True)
assert sum(p.numel() for p in net.parameters()) == rec["parameters"] == 28559116
print("verified", path, rec["ema"])

dual = Path("checkpoints/time-v1/time.safetensors")
if dual.exists():
    with safe_open(dual, framework="pt", device="cpu") as f:
        for k, v in state.items():
            assert torch.equal(v, f.get_tensor("backbone." + k)), k
    print("Identical shared backbone tensors", len(state))
