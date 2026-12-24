"""Hard development split. Match the first three noise-v1 draws exactly."""

import json
from pathlib import Path
import time

import lightning as L
import numpy as np
from omegaconf import OmegaConf
import torch

from sudoku_flm.final_eval import SudokuFLM, digest
from sudoku_flm.monitor import write_json


@torch.no_grad()
def evaluate(mode, weight, *, run_name=None, model_type=SudokuFLM):
    out = Path("outputs/count-v1")
    root = (
        Path("outputs/benchmark") / (run_name or f"count-v1-{mode}-{weight}") / "hard"
    )
    cfg = OmegaConf.load(root / "config.yaml")
    path = Path("data/benchmark/hard/dev.jsonl")
    assert (
        digest(path)
        == json.loads((root / "run.json").read_text())["data"]["splits"]["dev"][
            "sha256"
        ]
    )
    ids = torch.tensor(
        [json.loads(s)["input_ids"] for s in path.read_text().splitlines()]
    )
    assert ids.shape == (1000, 180)
    start = time.monotonic()
    state = torch.load(
        root / "checkpoints/last.ckpt",
        mmap=True,
        weights_only=False,
        map_location="cpu",
    )
    assert state["global_step"] == state["ema"]["num_updates"] == 20000
    L.seed_everything(1)
    model = model_type(cfg, None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model.to("cuda")
    model.ema.move_shadow_params_to_device(model.device)
    model._eval_mode()
    model.eval()
    scores = []
    for seed in (1, 2, 3):
        torch.cuda.manual_seed(seed)
        pred = []
        for batch in ids.split(64):
            ans, meta = model.generate_samples(
                len(batch),
                num_steps=180,
                prefix_tokens=batch[:, :91].cuda(),
                prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
            )
            assert meta["nfe"] == 180
            pred.append(ans[:, 91:].cpu())
        pred = torch.cat(pred)
        ok = (pred == ids[:, 91:]).all(1).numpy()
        with np.load(f"outputs/noise-v1/hard/{seed:02}.npz") as base:
            assert str(base["data"]) == digest(path) and int(base["seed"]) == seed
            ref = base["correct"]
        np.savez_compressed(
            out / f"{mode}-{seed}.npz", pred=pred.numpy().astype("uint8"), correct=ok
        )
        scores.append(
            dict(
                seed=seed,
                baseline=int(ref.sum()),
                correct=int(ok.sum()),
                gain=int((ok & ~ref).sum()),
                lost=int((ref & ~ok).sum()),
            )
        )
        print(mode, scores[-1], flush=True)
    result = dict(
        mode=mode,
        weight=weight,
        scores=scores,
        eval_seconds=time.monotonic() - start,
        training=json.loads((root / "cost.json").read_text()),
        checkpoint=digest(root / "checkpoints/last.ckpt"),
    )
    write_json(out / f"{mode}.json", result)


if __name__ == "__main__":
    import sys

    evaluate(sys.argv[1], Path("outputs/count-v1/weight.txt").read_text().strip())
