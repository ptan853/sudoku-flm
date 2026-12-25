"""Verify local EMA exports and record measured compute for the Hard ablation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from safetensors import safe_open

from sudoku_flm.probe import load_cpu
from sudoku_flm.grid_rope import GridRotary
from omegaconf import OmegaConf

here = Path(__file__).resolve().parent
out = Path("outputs/count-v1")


def verify(tag):
    record = json.loads((out / f"{tag}.json").read_text())
    train = record["training"]
    assert record["mode"] == tag and train["status"] == "completed"
    assert train["step"] == 20000
    export = out / "export"
    weights = Path("checkpoints/hard-v1") / f"{tag}.safetensors"
    receipt = (export / f"{tag}.sha256").read_text().splitlines()
    expected = {line.split()[1]: line.split()[0] for line in receipt}
    # Raw logs are retained locally. The release includes only the audit inputs.
    archive = export / f"{tag}.tar.gz"
    for path in ([weights, archive] if archive.exists() else [weights]):
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected[path.name]
    name = "rope-v1" if tag == "R" else f"count-v1-{tag}-{record['weight']}"
    if tag == "S":
        name = "rope-shared"
    if tag == "K":
        name = "rope-blank"
    cfg = OmegaConf.load(Path("outputs/benchmark") / name / "hard/config.yaml")
    cls, _, _ = load_cpu()
    model = cls(cfg, 12)
    if tag in "RSK":
        model.rotary_emb = GridRotary(axes=2 if tag == "S" else 3)
    with safe_open(weights, framework="pt", device="cpu") as file:
        assert file.metadata()["source_sha256"] == record["checkpoint"]
        assert file.metadata()["mode"] == tag
        state = {
            k.removeprefix("backbone."): file.get_tensor(k)
            for k in file.keys()
            if k.startswith("backbone.")
        }
        assert all(torch.isfinite(v).all() for v in state.values())
        for k, value in model.state_dict().items():
            if k.startswith("rotary_emb.grid_"):
                torch.testing.assert_close(state[k], value)
        model.load_state_dict(state, strict=True)
    total = train["system/gpu_hours"] + record["eval_seconds"] / 3600
    return dict(
        model=tag,
        train_hours=round(train["system/gpu_hours"], 6),
        eval_seconds=round(record["eval_seconds"], 3),
        gpu_hours=round(total, 6),
        estimated_cny=round(train["hourly_cny"] * total, 4),
        checkpoint_sha256=record["checkpoint"],
        ema_sha256=expected[weights.name],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", action="store_true")
    shared = parser.parse_args().shared
    tags = "SK" if (out / "K.json").exists() else "S"
    rows = [verify(tag) for tag in (tags if shared else "ABPMR")]
    if shared:
        here = here.parent / "rope-v1"
    with (here / "compute.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("GPU hours", sum(r["gpu_hours"] for r in rows))
    print("Estimated CNY", sum(r["estimated_cny"] for r in rows))
