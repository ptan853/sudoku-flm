"""Export a verified inference snapshot after the formal run."""

import json
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from entry import MaxFLM, final_eval

d = sys.argv[1]
assert d in ("hard", "medium", "easy")
root = Path("outputs/benchmark/time-strat") / d
out = Path("outputs/time-strat")
folder = out / d
folder.mkdir(exist_ok=True)
record = json.loads((root / "validation/result.json").read_text())
checkpoint = root / "checkpoints/last.ckpt"
assert final_eval.digest(checkpoint) == record["checkpoint"]
state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
assert state["global_step"] == state["ema"]["num_updates"] == 20000
model = MaxFLM(OmegaConf.load(root / "config.yaml"), None)
torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
model.ema.load_state_dict(state["ema"])
model._eval_mode()
params = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
weights = out / f"S-{d}.safetensors"
save_file(
    params,
    str(weights),
    metadata={
        "mode": "time-strat",
        "difficulty": d,
        "source_sha256": record["checkpoint"],
    },
)
loaded = load_file(str(weights))
assert params.keys() == loaded.keys() and all(
    torch.equal(loaded[k], v) and torch.isfinite(v).all() for k, v in params.items()
)
with weights.open("rb") as f:
    for i in range(7):
        (folder / f"emaT.part{i:02d}").write_bytes(f.read(16 * 1024**2))
    assert not f.read(1)
small = out / f"S-{d}.tar.gz"
(folder / "time.tar.gz").write_bytes(small.read_bytes())
(folder / "evidence.sha256").write_text(f"{final_eval.digest(small)}  time.tar.gz\n")
(folder / "time.sha256").write_text(f"{final_eval.digest(weights)}  time.safetensors\n")
print(d, "exported", flush=True)
