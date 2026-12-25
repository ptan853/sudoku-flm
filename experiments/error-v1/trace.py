"""Replay the original three Hard dev seeds with R, recording denoiser outputs."""

import json
from pathlib import Path
import sys
import time

import lightning as L
import numpy as np
import torch
from omegaconf import OmegaConf

from sudoku_flm.final_eval import digest

sys.path.insert(0, str(Path("experiments/rope-v1").resolve()))
from run import GridFLM  # noqa: E402
from analyze import cells, rounds  # noqa: E402

out = Path("outputs/count-v1")
root = Path("outputs/benchmark/rope-v1/hard")


def summarize(hit, confident, mask):
    h = hit[:, mask]
    stable = np.logical_and.accumulate(h[::-1])[::-1]
    sure = np.logical_and.accumulate(confident[:, mask][::-1])[::-1]
    good = h[-1]
    return dict(
        count=h.shape[1],
        final_correct=int(good.sum()),
        ever_right_final_wrong=int((h.any(0) & ~good).sum()),
        right_at_90_final_wrong=int((h[89] & ~good).sum()),
        stable_quantiles_correct=np.percentile(
            stable[:, good].argmax(0) + 1, [10, 25, 50, 75, 90]
        ).tolist(),
        snapshots={
            k: [int(x[k - 1].sum()) for x in (h, stable, sure)]
            for k in (1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 150, 165, 175, 180)
        },
    )


@torch.no_grad()
def main():
    start = time.monotonic()
    path = Path("data/benchmark/hard/dev.jsonl")
    assert (
        digest(path)
        == json.loads((root / "run.json").read_text())["data"]["splits"]["dev"][
            "sha256"
        ]
    )
    ids = torch.tensor(
        [json.loads(x)["input_ids"] for x in path.read_text().splitlines()]
    )
    ckpt = root / "checkpoints/last.ckpt"
    assert digest(ckpt) == json.loads((out / "R.json").read_text())["checkpoint"]
    state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    L.seed_everything(1)
    model = GridFLM(OmegaConf.load(root / "config.yaml"), None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model.to("cuda")
    model.ema.move_shadow_params_to_device(model.device)
    model._eval_mode()
    model.eval()
    original = model.forward

    def record(**kwargs):
        lp = original(**kwargs)
        top.append(lp[:, 91:].argmax(-1).to(torch.uint8))
        sure.append(
            lp[:, 91:].gather(-1, truth.unsqueeze(-1)).squeeze(-1).float().exp() >= 0.9
        )
        return lp

    model.forward = record
    hits, high = [], []
    for seed in (1, 2, 3):
        torch.cuda.manual_seed(seed)
        preds = []
        for batch in ids.split(64):
            truth = batch[:, 91:].cuda()
            top, sure = [], []
            ans, meta = model.generate_samples(
                len(batch),
                num_steps=180,
                prefix_tokens=batch[:, :91].cuda(),
                prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
            )
            assert meta["nfe"] == len(top) == 180 and torch.equal(top[-1], ans[:, 91:])
            preds.append(ans[:, 91:].cpu())
            hits.append((torch.stack(top) == truth).cpu().numpy()[:, :, cells])
            high.append(torch.stack(sure).cpu().numpy()[:, :, cells])
        with np.load(out / f"R-{seed}.npz") as f:
            assert np.array_equal(torch.cat(preds).numpy(), f["pred"])
        print("matched", seed, flush=True)
    depth = np.tile(
        rounds(ids.numpy()[:, cells + 1], ids.numpy()[:, cells + 91]), (3, 1)
    )
    h = np.concatenate(hits, 1)
    c = np.concatenate(high, 1)
    stats = {
        label: summarize(h, c, m)
        for label, m in {
            "given": depth == 0,
            "blank": depth != 0,
            "early": (depth >= 1) & (depth <= 3),
            "middle": (depth >= 4) & (depth <= 6),
            "late": (depth < 0) | (depth >= 7),
        }.items()
    }
    stats["seconds"] = time.monotonic() - start
    (out / "export/trace.json").write_text(json.dumps(stats, indent=2))
    print("trace done", stats["seconds"])


if __name__ == "__main__":
    main()
