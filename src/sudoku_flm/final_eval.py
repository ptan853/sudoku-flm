"""Single-draw exact match from a trusted local Lightning checkpoint."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import lightning as L
import torch
from omegaconf import OmegaConf

from .board import Layout
from .dataset import DIFFICULTIES, settings
from .monitor import write_json
from .train import SudokuFLM
from .upstream import REVISION


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, required=True)
    parser.add_argument("--run", default="repro-v1")
    parser.add_argument("--smoke", action="store_true", help="Check on smoke/dev only")
    args = parser.parse_args()
    profile, split = ("smoke", "dev") if args.smoke else ("benchmark", "validation")
    root = Path("outputs") / profile / args.run / args.difficulty
    out = root / split
    source = Path("data") / profile / args.difficulty
    run = json.loads((root / "run.json").read_text())
    cfg = OmegaConf.load(root / "config.yaml")
    data = run["data"]
    path = source / f"{split}.jsonl"
    if (
        data["config"] != settings(profile)
        or data["revision"] != REVISION
        or data["difficulty"] != args.difficulty
        or data["splits"][split]["sha256"] != digest(path)
        or cfg.sampler.steps != 180
        or cfg.sampler.predictor != "flm_euler"
    ):
        raise ValueError("Not the frozen data or sampler")
    ids = torch.tensor(
        [json.loads(s)["input_ids"] for s in path.read_text().splitlines()]
    )
    if ids.shape != (settings(profile)[split], 180):
        raise ValueError("Incomplete split")
    start = time.monotonic()
    ckpt = root / "checkpoints/last.ckpt"
    state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    step = state["global_step"]
    if not args.smoke and (step != 20000 or state["ema"]["num_updates"] != step):
        raise ValueError("Expected the final EMA checkpoint")
    L.seed_everything(1)
    model = SudokuFLM(cfg, None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model.to("cuda")
    model.ema.move_shadow_params_to_device(model.device)
    model._eval_mode()
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    sha = digest(ckpt)
    batch_size = 64
    n = Layout.prompt_len
    out.mkdir(exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError("Already evaluated")
    # Persist each completed batch and its RNG state for interruption recovery.
    session = {
        "checkpoint": sha,
        "data": digest(path),
        "batch": batch_size,
        "seed": 1,
        "steps": 180,
        "split": split,
        "updates": step,
    }
    history = out / "progress.json"
    if history.exists():
        progress = json.loads(history.read_text())
        if progress["session"] != session:
            raise ValueError("Different evaluation session")
        torch.cuda.set_rng_state(torch.tensor(progress["rng"], dtype=torch.uint8))
    else:
        progress = {
            "session": session,
            "rows": [],
            "sampling_seconds": 0.0,
            "elapsed": 0.0,
        }
    rows = progress["rows"]
    previous = progress["elapsed"]
    for i in range(len(rows), len(ids), batch_size):
        batch = ids[i : i + batch_size]
        prefix = batch[:, :n].cuda()
        lengths = torch.full((len(batch),), n, device="cuda")
        torch.cuda.synchronize()
        begin = time.monotonic()
        result, meta = model.generate_samples(
            len(batch), num_steps=180, prefix_tokens=prefix, prefix_lengths=lengths
        )
        pred = result[:, n:].cpu()
        progress["sampling_seconds"] += time.monotonic() - begin
        if meta["nfe"] != 180 or pred.shape != batch[:, n:].shape:
            raise ValueError("Unexpected output")
        for j, tokens in enumerate(pred):
            rows.append(
                {
                    "index": i + j,
                    "prediction": tokens.tolist(),
                    "correct": torch.equal(tokens, batch[j, n:]),
                }
            )
        progress["rng"] = torch.cuda.get_rng_state().tolist()
        progress["elapsed"] = previous + time.monotonic() - start
        write_json(history, progress)
        print(f"{split}: {len(rows)}/{len(ids)}", flush=True)
    if [r["index"] for r in rows] != list(range(len(ids))):
        raise ValueError("Missing or duplicated indices")
    correct = sum(r["correct"] for r in rows)
    write_json(out / "predictions.json", rows)
    summary = {
        **session,
        "difficulty": args.difficulty,
        "parameters": params,
        "gpu": torch.cuda.get_device_name(),
        "count": len(rows),
        "correct": correct,
        "accuracy_percent": 100 * correct / len(rows),
        "sampling_seconds": progress["sampling_seconds"],
        "eval_gpu_hours": (previous + time.monotonic() - start) / 3600,
    }
    write_json(out / "result.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
