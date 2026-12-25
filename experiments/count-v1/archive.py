"""Export the exact eval model and a separate compact audit package."""

from pathlib import Path
import json
import hashlib
import sys
import tarfile
import time

import torch
from safetensors.torch import save_file, load_file
from omegaconf import OmegaConf

from sudoku_flm.train import SudokuFLM

sys.path.insert(0, str(Path("experiments/rope-v1").resolve()))
from run import GridFLM  # noqa: E402

out = Path("outputs/count-v1")
export = out / "export"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(mode, *, run_name=None, model_type=None):
    result = json.loads((out / f"{mode}.json").read_text())
    name = "rope-v1" if mode == "R" else f"count-v1-{mode}-{result['weight']}"
    base = Path("outputs/benchmark") / (run_name or name) / "hard"
    checkpoint = base / "checkpoints/last.ckpt"
    assert sha(checkpoint) == result["checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    assert state["global_step"] == state["ema"]["num_updates"] == 20000
    cls = GridFLM if mode == "R" else SudokuFLM
    model = (model_type or cls)(OmegaConf.load(base / "config.yaml"), None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model._eval_mode()
    params = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    weights = export / f"{mode}.safetensors"
    tmp = weights.with_suffix(".tmp")
    save_file(
        params, str(tmp), metadata={"mode": mode, "source_sha256": result["checkpoint"]}
    )
    restored = load_file(str(tmp))
    assert params.keys() == restored.keys() and all(
        torch.equal(restored[k], v) for k, v in params.items()
    )
    tmp.replace(weights)
    small = export / f"{mode}.tar.gz"
    tmp = small.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for file in [
            out / f"{mode}.json",
            out / f"{mode}.log",
            *([out / "cuda.csv", out / "weight.txt"] if mode in "ABPM" else []),
            *(out / f"{mode}-{i}.npz" for i in [1, 2, 3]),
            *(
                base / x
                for x in (
                    "metrics.csv",
                    "run.json",
                    "cost.json",
                    "config.yaml",
                    "samples",
                    "tensorboard",
                )
            ),
        ]:
            tar.add(file)
    tmp.replace(small)
    receipt = export / f"{mode}.sha256"
    receipt.write_text("".join(f"{sha(p)}  {p.name}\n" for p in (weights, small)))
    print(time.strftime("%FT%T%z"), mode, receipt.read_text(), flush=True)


if __name__ == "__main__":
    export.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    end = time.monotonic() + 6 * 3600
    for mode in "ABPMR":
        while not (out / f"{mode}.json").exists():
            if time.monotonic() > end:
                raise TimeoutError(mode)
            time.sleep(8)
        if not (export / f"{mode}.sha256").exists():
            archive(mode)
