"""Paired dev-only sensitivity sweep on frozen time-max EMA weights."""

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

here = Path(__file__).resolve().parent
out = Path("outputs/rho-dev")
levels = (0.001, 0.0001, 0.0005, 0.00001, 0.005, 0.01, 0.0)
hashes = {
    "easy": "c63ed45b3a7e76f6f2780027d104d3455fa24cf0bd85130a5a3388671080a062",
    "medium": "1c3241aee4ae97382ea184bcce60f5a86347453400db2ec7b3940f7ac410bd3a",
    "hard": "eb2a919923160521aeeda9fb5f034f347d74f4a524ab5d0e190e0eb23425dd7a",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dev(d):
    path = Path("data/benchmark") / d / "dev.jsonl"
    manifest = json.loads(
        (here.parent / "formal-v1" / f"{d}.manifest.json").read_text()
    )
    assert digest(path) == manifest["splits"]["dev"]["sha256"]
    x = np.asarray(
        [json.loads(line)["input_ids"] for line in path.read_text().splitlines()]
    )
    assert x.shape == (1000, 180)
    return x


def archive(d, rho):
    return out / f"{d}-{round(rho * 1e6):05d}.npz"


def main():
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from sudoku_flm.token_time import digits

    sys.path.insert(0, str(here.parent / "time-max"))
    from entry import MaxFLM

    assert torch.cuda.is_available()
    out.mkdir(parents=True, exist_ok=True)
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        digest(Path(__file__)),
        flush=True,
    )
    for d in hashes:
        weights = Path(
            "outputs/time-max/time.safetensors"
            if d == "hard"
            else f"outputs/time-ext/S-{d}.safetensors"
        )
        assert digest(weights) == hashes[d]
        cfg = OmegaConf.load(Path("outputs/benchmark/time-max") / d / "config.yaml")
        model = MaxFLM(cfg, None)
        model.load_state_dict(load_file(str(weights)), strict=True)
        model.cuda().eval()
        sampler = model.sampler
        ids = torch.from_numpy(dev(d))
        prefix = ids[:, :91].contiguous().cuda()
        mask = digits("cuda")
        with torch.no_grad():
            for rho in levels:
                path = archive(d, rho)
                if path.exists():
                    with np.load(path) as z:
                        assert z["ema"].item() == hashes[d] and z[
                            "code"
                        ].item() == digest(Path(__file__))
                    continue
                sampler.mode = "sync" if not rho else "max"
                sampler.rho = rho
                torch.cuda.manual_seed(1)
                noise = hashlib.sha256()
                start = time.monotonic()
                results = []
                for batch in prefix.split(64):
                    state = sampler.init_state(
                        model,
                        len(batch),
                        num_steps=180,
                        prefix_tokens=batch,
                        prefix_lengths=torch.full((len(batch),), 91, device="cuda"),
                    )
                    noise.update(state.xt.cpu().numpy().tobytes())
                    while not state.done:
                        sampler.step(model, state)
                    assert state.nfe == 180
                    results.append(
                        (
                            state.xt[:, 91:].byte().cpu(),
                            state.finish[:, mask].byte().cpu(),
                        )
                    )
                pred, finish = [torch.cat(a).numpy() for a in zip(*results)]
                assert (
                    finish.shape == (1000, 81)
                    and finish.min() >= 1
                    and finish.max() <= 180
                )
                seconds = time.monotonic() - start
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    pred=pred,
                    finish=finish,
                    noise=noise.hexdigest(),
                    ema=hashes[d],
                    rho=rho,
                    code=digest(Path(__file__)),
                    seconds=seconds,
                )
                tmp.replace(path)
                print(
                    d,
                    rho,
                    int((pred == ids[:, 91:].numpy()).all(1).sum()),
                    round(seconds, 2),
                    noise.hexdigest()[:12],
                    flush=True,
                )
        del model, sampler, state
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
