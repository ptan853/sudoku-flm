"""Frozen Gaussian FLM. Run from repo root on the dev splits only."""
import csv
import json
import time
from pathlib import Path

import lightning as L
import numpy as np
import torch
from omegaconf import OmegaConf

from sudoku_flm.final_eval import SudokuFLM, digest, Layout


@torch.no_grad()
def run(d, sha):
    base = Path("outputs/benchmark/repro-v1") / d
    out = Path("outputs/noise-v1") / d
    out.mkdir(parents=True, exist_ok=True)
    path = Path("data/benchmark") / d / "dev.jsonl"
    ckpt = base / "checkpoints/last.ckpt"
    cfg = OmegaConf.load(base / "config.yaml")
    manifest = json.loads((base / "run.json").read_text())["data"]
    assert digest(ckpt) == sha and digest(path) == manifest["splits"]["dev"]["sha256"]
    assert cfg.sampler.steps == 180 and cfg.sampler.predictor == "flm_euler"
    ids = torch.tensor([json.loads(s)["input_ids"] for s in path.read_text().splitlines()])
    assert ids.shape == (1000, 180)
    n = Layout.prompt_len
    assert n == 91
    state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    assert state["global_step"] == state["ema"]["num_updates"] == 20000
    L.seed_everything(1)
    model = SudokuFLM(cfg, None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model.to("cuda")
    model.ema.move_shadow_params_to_device(model.device)
    model._eval_mode()
    model.eval()
    for seed in range(1, 21):
        dst = out / f"{seed:02}.npz"
        if dst.exists():
            continue
        t = time.monotonic()
        torch.cuda.manual_seed(seed)
        preds = []
        for batch in ids.split(64):
            result, meta = model.generate_samples(
                len(batch), num_steps=180, prefix_tokens=batch[:, :n].cuda(),
                prefix_lengths=torch.full((len(batch),), n, device="cuda"))
            assert meta["nfe"] == 180
            preds.append(result[:, n:].cpu())
        pred = torch.cat(preds)
        assert pred.shape == (1000, 89) and pred.min() >= 0 and pred.max() < 12
        correct = (pred == ids[:, n:]).all(dim=1)
        seconds = time.monotonic() - t
        tmp = dst.with_suffix(".partial.npz")
        np.savez_compressed(tmp, pred=pred.numpy().astype("uint8"), correct=correct.numpy(),
                            seed=seed, seconds=seconds, checkpoint=sha, data=digest(path))
        tmp.replace(dst)
        print(time.strftime("%FT%T%z"), d, seed, int(correct.sum()), int(correct[:320].sum()), round(seconds, 2), flush=True)


if __name__ == "__main__":
    print(time.strftime("%FT%T%z"), torch.cuda.get_device_name(), torch.__version__)
    with open("experiments/repro-v1/results.csv") as f:
        for row in csv.DictReader(f):
            run(row["difficulty"], row["checkpoint_sha256"])
    print(time.strftime("%FT%T%z"), "DONE")
