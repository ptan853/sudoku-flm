"""Same-noise, one-pass Hard dev comparison on the final EMA. No validation access."""

import hashlib
import json
import time
import tarfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file, load_file
from entry import MaxFLM, train
from sudoku_flm.token_time import digits

root = Path("outputs/benchmark/time-max/hard")
dest = Path("outputs/time-max")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def main():
    dest.mkdir(exist_ok=True)
    path = root / "checkpoints/last.ckpt"
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    assert ckpt["global_step"] == ckpt["ema"]["num_updates"] == 20000
    model = MaxFLM(OmegaConf.load(root / "config.yaml"), None)
    torch.nn.Module.load_state_dict(model, ckpt["state_dict"], strict=True)
    model.ema.load_state_dict(ckpt["ema"])
    model._eval_mode()
    model.eval()
    ema = dest / "time.safetensors"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(
        state, str(ema), metadata={"mode": "time-max", "source_sha256": digest(path)}
    )
    check = load_file(str(ema))
    assert all(
        torch.equal(check[k], v) and torch.isfinite(v).all() for k, v in state.items()
    )
    receipt = dest / "time.sha256"
    receipt.write_text(f"{digest(ema)}  {ema.name}\n")
    print("EMA ready", flush=True)
    model.cuda()
    _, dev, manifest = train.load_data("benchmark", "hard")
    assert manifest == json.loads((root / "run.json").read_text())["data"]
    dev = dev.cuda()
    mask = digits("cuda")
    sampler = model.sampler
    results = {
        "checkpoint": digest(path),
        "ema": digest(ema),
        "rho": sampler.rho,
        "seed": 1,
        "steps": 180,
        "parameters": sum(p.numel() for p in model.parameters()),
        "modes": {},
    }
    arrays = {}
    for mode in ("sync", "max"):
        t0 = time.monotonic()
        torch.cuda.manual_seed(1)
        sampler.mode = mode
        rows = []
        for batch in dev.split(64):
            state = sampler.init_state(
                model,
                len(batch),
                num_steps=180,
                prefix_tokens=batch[:, :91],
                prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
            )
            estimated = torch.zeros_like(state.gamma)
            snapshots = []

            def capture(step, old, just, choice, score, conf):
                assert score is None
                estimated.copy_(torch.where(just, conf, estimated))
                if step in (1, 10, 30, 60, 90, 120, 150, 180):
                    snapshots.append(
                        torch.stack(
                            [
                                torch.where(
                                    old == 1, state.xt.argmax(-1), choice
                                ).float(),
                                conf,
                            ],
                            -1,
                        )
                    )

            sampler.observe = capture
            while not state.done:
                sampler.step(model, state)
            assert state.nfe == 180 and (state.finish[:, mask] > 0).all()
            rows.append(
                (
                    state.xt[:, 91:],
                    state.finish[:, mask],
                    estimated[:, mask],
                    torch.stack(snapshots, dim=1)[:, :, mask],
                )
            )
        pred, finish, conf, snaps = (torch.cat(items) for items in zip(*rows))
        assert torch.isfinite(snaps).all()
        ok = (pred == dev[:, 91:]).all(1)
        rec = dict(
            correct=int(ok.sum()),
            first500=int(ok[:500].sum()),
            last500=int(ok[500:].sum()),
            mean_finish=finish.float().mean().item(),
            seconds=time.monotonic() - t0,
        )
        results["modes"][mode] = rec
        for key, x in zip(
            ("pred", "finish", "max", "snap"),
            (pred, finish, conf, snaps),
            strict=True,
        ):
            arrays[mode + "_" + key] = (
                x.cpu()
                .numpy()
                .astype(np.uint8 if key in ("pred", "finish") else np.float32)
            )
        print(mode, rec, flush=True)
    results["cross"] = {}
    for difficulty in ("easy", "medium"):
        _, other, manifest = train.load_data("benchmark", difficulty)
        frozen = Path("experiments/formal-v1") / f"{difficulty}.manifest.json"
        assert manifest == json.loads(frozen.read_text())
        assert len(other) == 1000
        sampler.observe = None
        sampler.mode = "max"
        torch.cuda.manual_seed(1)
        t0 = time.monotonic()
        predictions = []
        for batch in other.cuda().split(64):
            pred, meta = model.generate_samples(
                len(batch),
                num_steps=180,
                prefix_tokens=batch[:, :91],
                prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
            )
            assert meta["nfe"] == 180
            predictions.append(pred[:, 91:].cpu())
        pred = torch.cat(predictions)
        assert pred.shape == (1000, 89)
        arrays[difficulty + "_pred"] = pred.numpy().astype(np.uint8)
        record = dict(
            correct=int((pred == other[:, 91:]).all(1).sum()),
            seconds=time.monotonic() - t0,
            mode="max",
            dev_sha256=manifest["splits"]["dev"]["sha256"],
        )
        results["cross"][difficulty] = record
        print(difficulty, record, flush=True)
    (dest / "result.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(dest / "dev.npz", **arrays)
    small = dest / "time.tar.gz"
    with tarfile.open(small, "w:gz") as tar:
        for p in [
            dest / "result.json",
            dest / "dev.npz",
            dest / "train.log",
            *(
                root / n
                for n in (
                    "cost.json",
                    "run.json",
                    "metrics.csv",
                    "config.yaml",
                    "samples",
                    "tensorboard",
                )
            ),
        ]:
            tar.add(p)
    (dest / "evidence.sha256").write_text(f"{digest(small)}  {small.name}\n")


if __name__ == "__main__":
    main()
