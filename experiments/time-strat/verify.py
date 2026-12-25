"""Offline verification for the single-head EMA and inference bundle."""

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from safetensors import safe_open
import torch

from sudoku_flm.grid_rope import GridRotary
from sudoku_flm.probe import load_cpu

import sys

d = sys.argv[1]
ext = "--uniform" in sys.argv
root = Path("outputs/time-ext" if ext else "outputs/time-strat") / d
raw = Path("outputs/benchmark/time-max" if ext else "outputs/benchmark/time-strat") / d
rec = json.loads((raw / "validation/result.json").read_text())
path = (
    Path("checkpoints/time-ext" if ext else "checkpoints/time-strat")
    / f"{d}.safetensors"
)
for name, receipt in [(path, "time"), (root / "time.tar.gz", "evidence")]:
    with name.open("rb") as f:
        ha = hashlib.file_digest(f, "sha256").hexdigest()
    assert (root / f"{receipt}.sha256").read_text().split() == [
        ha,
        "time.safetensors" if name == path else name.name,
    ]

cls, _, _ = load_cpu()
net = cls(OmegaConf.load(raw / "config.yaml"), 12)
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
print("verified", path, rec["checkpoint"])
