"""Load each exported EMA into the CPU backbone and verify its provenance."""

from pathlib import Path
import sys

from omegaconf import OmegaConf
from safetensors import safe_open
import torch

from sudoku_flm.grid_rope import GridRotary
from sudoku_flm.probe import load_cpu
from audit import names, raw, read, save, sha, store


def verify(tag, difficulty):
    key = f"{tag}-{difficulty}"
    root = raw / names[tag] / difficulty
    source = read(root / "validation/result.json")["checkpoint"]
    if difficulty == "hard":
        weight = Path(f"checkpoints/hard-v1/{tag}.safetensors")
        receipt = Path(f"outputs/count-v1/export/{tag}.sha256")
    else:
        weight = Path(f"checkpoints/formal-v1/{key}.safetensors")
        receipt = store / key / f"{key}.sha256"
    hashes = {s.split()[1]: s.split()[0] for s in receipt.read_text().splitlines()}
    digest = sha(weight)
    assert digest == hashes[weight.name]
    cls, _, _ = load_cpu()
    model = cls(OmegaConf.load(root / "config.yaml"), 12)
    model.rotary_emb = GridRotary(axes=3)
    with safe_open(weight, framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta["mode"] == tag and meta["source_sha256"] == source
        if difficulty != "hard":
            assert meta["difficulty"] == difficulty
        state = {
            k.removeprefix("backbone."): f.get_tensor(k)
            for k in f.keys()
            if k.startswith("backbone.")
        }
        assert all(torch.isfinite(t).all() for t in state.values())
        for k, v in model.state_dict().items():
            if k.startswith("rotary_emb.grid_"):
                torch.testing.assert_close(state[k], v)
        model.load_state_dict(state, strict=True)
    print(key, "verified")
    return dict(key=key, path=str(weight), ema_sha256=digest, source_sha256=source)


if __name__ == "__main__":
    rows = [
        verify(tag, d)
        for d in sys.argv[1:] or ("easy", "medium", "hard")
        for tag in "RK"
    ]
    if not sys.argv[1:]:
        save("weights.csv", rows)
