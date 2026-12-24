"""Paired gradient measurements on frozen training checkpoints. No optimizer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from sudoku_flm.count import count_loss


def metrics(x, y):
    def dot(a, b):
        return torch.stack(
            [torch.dot(u.flatten(), v.flatten()) for u, v in zip(a, b, strict=True)]
        ).sum()

    nx, ny = dot(x, x).sqrt(), dot(y, y).sqrt()
    return nx.item(), ny.item(), (dot(x, y) / (nx * ny).clamp_min(1e-20)).item()


def measure(net, ids, t, gamma, forward):
    target = F.one_hot(ids, 12).float()
    z = (1 - gamma) * torch.randn_like(target) + gamma * target
    z[:, :91] = target[:, :91]
    lp = forward(xt=z, sigma=t).float()[:, 91:]
    ce = -(lp * target[:, 91:]).sum(-1).mean()
    params = [p for p in net.parameters() if p.requires_grad]

    def grad(loss, keep):
        return torch.autograd.grad(
            loss, params, retain_graph=keep, allow_unused=True, materialize_grads=True
        )

    g = grad(ce, True)
    paired = []
    for mode in ("A", "B"):
        count = count_loss(lp.exp(), ids[:, 1:90], mode)
        aux = grad(count, mode == "A")
        nc, na, cos = metrics(g, aux)
        if mode == "A":
            first = aux
        else:
            agreement = metrics(first, aux)[2]
        paired.append(
            dict(
                mode=mode,
                ce=float(ce.detach()),
                count=float(count.detach()),
                ce_norm=nc,
                count_norm=na,
                ratio=na / max(nc, 1e-12),
                cos=cos,
            )
        )
    for row in paired:
        yield dict(**row, ab_cos=agreement)


def main(cpu):
    base = Path("outputs/benchmark/repro-v1/hard")
    out = Path("outputs/count-v1")
    out.mkdir(parents=True, exist_ok=True)
    raw = Path("data/benchmark/hard/train.jsonl").read_bytes()
    manifest = json.loads((base / "run.json").read_text())
    assert (
        hashlib.sha256(raw).hexdigest() == manifest["data"]["splits"]["train"]["sha256"]
    )
    ids = torch.tensor([json.loads(s)["input_ids"] for s in raw.splitlines()])
    torch.manual_seed(1)
    if cpu:
        from sudoku_flm.probe import Probe

        torch.set_num_threads(2)
        model = Probe()
        net = model.net
        # The local probe has no upstream dataset dependencies. Discard the
        # tokenizer stored in Lightning metadata, and strictly load the network.
        sys.modules["dataloader"] = types.SimpleNamespace(
            SudokuTokenizer=type("SudokuTokenizer", (), {})
        )
        paths = [Path("checkpoints/repro-v1/hard/last.ckpt")]
        reps, device = 1, "cpu"
    else:
        from sudoku_flm.train import SudokuFLM, OmegaConf

        cfg = OmegaConf.load(base / "config.yaml")
        torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
        model = SudokuFLM(cfg, None).cuda()
        net = model.backbone
        paths = [
            base / f"checkpoints/step-{i:06}.ckpt" for i in range(5000, 20001, 5000)
        ]
        reps, device = 10, "cuda"
    records = []
    for path in [None, *paths]:
        if cpu and path:
            with path.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    in Path("checkpoints/repro-v1/SHA256SUMS").read_text()
                )
        step = 0
        if path:
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            net.load_state_dict(
                {
                    k[9:]: v
                    for k, v in state["state_dict"].items()
                    if k.startswith("backbone.")
                },
                strict=True,
            )
            step = state["global_step"]
        net.train()
        torch.manual_seed(42)
        # -1 is the mixed-time training distribution. Other bins are descriptive.
        for bucket in range(-1, 10 if step else 0):
            for repeat in range((4 if cpu else 10) if bucket == -1 else reps):
                size = (8 if cpu else 256) if bucket == -1 else (4 if cpu else 64)
                batch = ids[torch.randint(len(ids), (size,))].to(device)
                if bucket == -1:
                    t = (
                        torch.arange(size, device=device)
                        + torch.rand(size, device=device)
                    ) / size
                    t = t[torch.randperm(size, device=device)]
                else:
                    t = (bucket + torch.rand(size, device=device)) / 10
                gamma = model._alpha_t_to_gamma(t)[:, None, None]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=not cpu):
                    for row in measure(net, batch, t, gamma, model.forward):
                        records.append(
                            dict(
                                step=step,
                                bucket=bucket,
                                repeat=repeat,
                                gamma=gamma.mean().item(),
                                **row,
                            )
                        )
        print("Measured", path or "initialization", flush=True)
    with (out / f"{device}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    ratio = []
    for mode in ("A", "B"):
        rows = [
            r
            for r in records
            if r["bucket"] == -1 and r["mode"] == mode and r["ce_norm"] > 1e-7
        ]
        ratios = [r["ratio"] for r in rows]
        ratio.append(np.percentile(ratios, [50, 95]))
        print(
            mode,
            "gradient ratio median,p95",
            ratio[-1],
            "median cosine",
            np.median([r["cos"] for r in rows]),
        )
    weight = min(0.1 / max(r[0] for r in ratio), 0.2 / max(r[1] for r in ratio))
    assert np.isfinite(weight) and weight > 0
    if not cpu:
        (out / "weight.txt").write_text(f"{weight:.6g}\n")
    print("Shared coefficient", weight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args().cpu)
