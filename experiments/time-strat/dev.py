"""Paired Hard dev only. Run after formal Hard evaluation, without changing selection."""

import json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import torch
from entry import MaxFLM, train, final_eval
from sudoku_flm.error_types import summarize


@torch.no_grad()
def main():
    root = Path("outputs/benchmark/time-strat/hard")
    model = MaxFLM(OmegaConf.load(root / "config.yaml"), None)
    path = root / "checkpoints/last.ckpt"
    assert (
        final_eval.digest(path)
        == json.loads((root / "validation/result.json").read_text())["checkpoint"]
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    torch.nn.Module.load_state_dict(model, ckpt["state_dict"], strict=True)
    model.ema.load_state_dict(ckpt["ema"])
    model._eval_mode()
    model.eval().cuda()
    _, dev, manifest = train.load_data("benchmark", "hard")
    assert manifest == json.loads((root / "run.json").read_text())["data"]
    torch.cuda.manual_seed(1)
    rows = []
    for batch in dev.cuda().split(64):
        result, meta = model.generate_samples(
            len(batch),
            num_steps=180,
            prefix_tokens=batch[:, :91],
            prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
        )
        assert meta["nfe"] == 180
        rows.append(result[:, 91:].cpu())
    pred = torch.cat(rows).numpy()
    prev = np.load("outputs/time-max/dev.npz")["max_pred"]
    y = dev.numpy()[:, 91:]
    a = (prev == y).all(1)
    b = (pred == y).all(1)
    assert a.sum() == 836 and len(b) == 1000
    out = summarize(dev.tolist(), pred.tolist())
    out.update(
        gains=int((b & ~a).sum()),
        losses=int((a & ~b).sum()),
        last500=int(b[500:].sum()),
    )
    np.savez_compressed("outputs/time-strat/hard-dev.npz", pred=pred.astype(np.uint8))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
