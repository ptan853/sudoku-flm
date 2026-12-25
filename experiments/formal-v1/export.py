"""Publish a receipt only after checking EMA tensors against the frozen checkpoint."""

import json
import sys
import tarfile
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from entry import GridFLM, BlankFLM, final_eval


def export(tag, d):
    cls, name = {"R": (GridFLM, "rope-v1"), "K": (BlankFLM, "rope-blank")}[tag]
    root = Path("outputs/benchmark") / name / d
    out = Path("outputs/formal-v1")
    key = f"{tag}-{d}"
    folder = out / key
    folder.mkdir(exist_ok=True)
    record = json.loads((root / "validation/result.json").read_text())
    checkpoint = root / "checkpoints/last.ckpt"
    assert final_eval.digest(checkpoint) == record["checkpoint"]
    assert record["parameters"] == 28559116 and record["count"] == 2000
    assert json.loads((root / "cost.json").read_text())["status"] == "completed"
    files = []
    if d != "hard":
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=False, mmap=True
        )
        assert state["global_step"] == state["ema"]["num_updates"] == 20000
        model = cls(OmegaConf.load(root / "config.yaml"), None)
        torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
        model.ema.load_state_dict(state["ema"])
        model._eval_mode()
        params = {
            k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
        }
        weights = folder / f"{key}.safetensors"
        save_file(
            params,
            str(weights),
            metadata={
                "mode": tag,
                "difficulty": d,
                "source_sha256": record["checkpoint"],
            },
        )
        loaded = load_file(str(weights))
        assert params.keys() == loaded.keys() and all(
            torch.equal(loaded[k], v) for k, v in params.items()
        )
        files.append(weights)
    small = folder / f"{key}.tar.gz"
    with tarfile.open(small, "w:gz") as tar:
        for item in (
            "metrics.csv",
            "run.json",
            "config.yaml",
            "cost.json",
            "validation/result.json",
            "validation/predictions.json",
        ):
            tar.add(root / item)
        if d != "hard":
            for item in ("samples", "tensorboard"):
                tar.add(root / item)
            tar.add(out / f"{key}.train.log")
        tar.add(out / f"{key}.eval.log")
        tar.add(out / "environment.txt", arcname=str(folder / "environment.txt"))
    files.append(small)
    receipt = folder / f"{key}.sha256"
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text("".join(f"{final_eval.digest(f)}  {f.name}\n" for f in files))
    tmp.replace(receipt)


if __name__ == "__main__":
    torch.set_num_threads(1)
    export(*sys.argv[1:])
