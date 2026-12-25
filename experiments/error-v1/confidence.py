"""Observe R and K on archived Hard dev draws. No feedback into sampling."""

import json
from pathlib import Path
import sys
import time

import lightning as L
import numpy as np
from omegaconf import OmegaConf
import torch

from sudoku_flm.final_eval import digest

sys.path.insert(0, str(Path("experiments/rope-v1").resolve()))
from run import GridFLM  # noqa: E402
from blank import BlankFLM  # noqa: E402

out = Path("outputs/count-v1")
dest = Path("outputs/formal-v1/confidence")


def analyze(p, h, token, truth):
    # [180, 3000*51]. Count each cell once per threshold, at first crossing.
    hit = token == truth
    stats = dict(
        cells=truth.size,
        entropy_increase_fraction=float((np.diff(h, axis=0) > 1e-4).mean()),
        any_entropy_rise_01=int((np.diff(h, axis=0) > 0.1).any(0).sum()),
        steps=[],
        crossings=[],
    )
    for k in range(len(p)):
        sure = p[k] >= 0.95
        stats["steps"].append(
            dict(
                step=k + 1,
                entropy=float(h[k].mean()),
                pmax=float(p[k].mean()),
                correct=int(hit[k].sum()),
                sure=int(sure.sum()),
                sure_wrong=int((sure & ~hit[k]).sum()),
            )
        )
    for threshold in (0.9, 0.95, 0.99, 0.999):
        candidate = (p >= threshold) & (token >= 1) & (token <= 9)
        for window in (1, 5):
            ok = candidate.copy()
            for shift in range(1, window):
                ok[:shift] = False
                ok[shift:] &= candidate[:-shift] & (token[shift:] == token[:-shift])
            first = ok.argmax(0)
            for limit in (10, 30, 60, 180):
                j = np.flatnonzero(ok.any(0) & (first < limit))
                pick = token[first[j], j]
                right = pick == truth[j]
                final = hit[-1, j]
                wrong = np.zeros(truth.size, bool)
                wrong[j] = ~right
                stats["crossings"].append(
                    dict(
                        threshold=threshold,
                        consecutive=window,
                        by=limit,
                        selected=int(j.size),
                        wrong=int((~right).sum()),
                        boards_with_wrong=int(wrong.reshape(-1, 51).any(1).sum()),
                        changed=int((pick != token[-1, j]).sum()),
                        corrected=int((~right & final).sum()),
                        spoiled=int((right & ~final).sum()),
                    )
                )
    return stats


@torch.no_grad()
def replay(tag):
    start = time.monotonic()
    name, cls = {"R": ("rope-v1", GridFLM), "K": ("rope-blank", BlankFLM)}[tag]
    root = Path("outputs/benchmark") / name / "hard"
    data = Path("data/benchmark/hard/dev.jsonl")
    assert (
        digest(data)
        == json.loads((root / "run.json").read_text())["data"]["splits"]["dev"][
            "sha256"
        ]
    )
    ids = torch.tensor(
        [json.loads(line)["input_ids"] for line in data.read_text().splitlines()]
    )
    ckpt = root / "checkpoints/last.ckpt"
    assert digest(ckpt) == json.loads((out / f"{tag}.json").read_text())["checkpoint"]
    state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    L.seed_everything(1)
    model = cls(OmegaConf.load(root / "config.yaml"), None)
    torch.nn.Module.load_state_dict(model, state["state_dict"], strict=True)
    model.ema.load_state_dict(state["ema"])
    model.to("cuda")
    model.ema.move_shadow_params_to_device(model.device)
    model._eval_mode()
    model.eval()
    original = model.forward

    def record(**kw):
        lp = original(**kw)
        scores = lp[:, 91:].float()
        prob = scores.softmax(dim=-1)
        value, idx = prob.max(-1)
        tokens.append(idx.to(torch.uint8))
        maxes.append(value)
        entropies.append(-(prob * prob.clamp_min(1e-30).log()).sum(-1))
        return lp

    model.forward = record
    buffers = [[], [], []]
    truth = ids[:, 91:][ids[:, 1:90] == 0].numpy()
    assert truth.size == 51000
    for seed in (1, 2, 3):
        torch.cuda.manual_seed(seed)
        preds = []
        for batch in ids.split(64):
            tokens, maxes, entropies = [], [], []
            ans, meta = model.generate_samples(
                len(batch),
                num_steps=180,
                prefix_tokens=batch[:, :91].cuda(),
                prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
            )
            assert meta["nfe"] == len(tokens) == 180
            mask = (batch[:, 1:90] == 0).numpy()
            preds.append(ans[:, 91:].cpu().numpy())
            for buf, s in zip(buffers, (maxes, entropies, tokens), strict=True):
                buf.append(torch.stack(s).cpu().numpy()[:, mask])
        with np.load(out / f"{tag}-{seed}.npz") as f:
            assert np.array_equal(np.concatenate(preds), f["pred"])
        print(tag, seed, "matched", flush=True)
    result = analyze(*(np.concatenate(b, axis=1) for b in buffers), np.tile(truth, 3))
    result["seconds"] = time.monotonic() - start
    path = dest / f"{tag}.json"
    path.write_text(json.dumps(result, indent=2))
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    dest.mkdir(exist_ok=True)
    for variant in ("K", "R"):
        replay(variant)
