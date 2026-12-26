"""Single-draw inference from a verified time-max EMA checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

from sudoku_flm.board import MASK, validate
from sudoku_flm.upstream import UPSTREAM

BASE = "https://github.com/ptan853/sudoku-flm/releases/download/models-v1"
HASHES = {
    "easy": "c63ed45b3a7e76f6f2780027d104d3455fa24cf0bd85130a5a3388671080a062",
    "medium": "1c3241aee4ae97382ea184bcce60f5a86347453400db2ec7b3940f7ac410bd3a",
    "hard": "eb2a919923160521aeeda9fb5f034f347d74f4a524ab5d0e190e0eb23425dd7a",
}


def weights(level, local, cache):
    def check(path):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[level]:
                raise ValueError(
                    f"Wrong SHA-256 for {level}: {path}. Check the model or remove the damaged cache file."
                )

    target = local or cache / f"{level}.safetensors"
    if local is None and not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {target.name} to {cache}", file=sys.stderr)
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with (
                urlopen(f"{BASE}/{target.name}", timeout=90) as response,
                path.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            check(path)
            os.replace(path, target)
        finally:
            path.unlink(missing_ok=True)
    else:
        check(target)
    return target


def encode(text):
    text = "".join(text.split()).replace(".", "0")
    if len(text) != 81 or not set(text) <= set("0123456789"):
        raise ValueError("Expected 81 digits, with 0 or . for blanks")
    rows = [list(map(int, text[i : i + 9])) for i in range(0, 81, 9)]
    boxes = [
        [rows[r + i][c + j] for i in range(3) for j in range(3)]
        for r in (0, 3, 6)
        for c in (0, 3, 6)
    ]
    for unit in [*rows, *zip(*rows), *boxes]:
        clues = [v for v in unit if v]
        if len(set(clues)) != len(clues):
            raise ValueError("Repeated clue in a row, column or box")
    return (
        [11]
        + [
            int(v) if v != "|" else 10
            for v in "|".join(text[i : i + 9] for i in range(0, 81, 9))
        ]
        + [11]
    )


def infer(path, prefix, device, seed):
    import torch
    from safetensors.torch import load_file
    from sudoku_flm.grid_rope import GridRotary
    from sudoku_flm.probe import Probe
    from sudoku_flm.token_time import TokenSampler, digits, lookup

    # Probe instantiates the pinned tiny FLM with a portable PyTorch RoPE kernel.
    ref = Probe()
    # Upstream forces legacy JIT fusion even on devices without a fuser.
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
    model = torch.nn.Module()
    model.backbone = ref.net
    model.backbone.rotary_emb = GridRotary()
    model.load_state_dict(load_file(str(path)), strict=True)
    model.lut_a2g, model.lut_g2a = ref.flow.build_luts(ref.vocab_size)
    lookup(model)
    model.device, model.dtype = ref.device, ref.dtype
    model.vocab_size, model.num_tokens = ref.vocab_size, ref.num_tokens
    model.eval()
    sampler = TokenSampler(ref.sampler, mode="max", rho=0.001)
    torch.manual_seed(seed)
    with torch.no_grad(), torch.jit.optimized_execution(False):
        # Use one CPU noise stream across backends for comparable single-board runs.
        state = sampler.init_state(
            model,
            1,
            num_steps=180,
            prefix_tokens=torch.tensor([prefix]),
            prefix_lengths=torch.tensor([91]),
        )
        model.device = torch.device(device)
        model.to(device)
        for key, value in vars(state).items():
            if torch.is_tensor(value):
                setattr(state, key, value.to(device))
        start = perf_counter()
        while not state.done:
            sampler.step(model, state)
        answer = state.xt[0, 91:].tolist()
        elapsed = perf_counter() - start
        finish = state.finish[0, digits(device)].tolist()
    try:
        validate(prefix + answer, MASK)
        error = None
    except ValueError as exc:
        error = str(exc)
    return dict(
        prediction=[v for i, v in enumerate(answer) if i % 10 != 9],
        valid=error is None,
        error=error,
        finish=finish,
        steps=state.nfe,
        seconds=round(elapsed, 3),
        seed=seed,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=HASHES, default="hard")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--example", action="store_true", help="Hard development puzzle 39"
    )
    src.add_argument("--puzzle", help="81 characters, 0 or . for blanks")
    parser.add_argument("--weights", type=Path, help="Local file, never download")
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/sudoku-flm/models-v1"
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        if not (UPSTREAM / "models/flm_dit.py").is_file():
            raise ValueError(
                "Run from the project root after git submodule update --init --recursive"
            )
        text = args.puzzle
        if args.example:
            text = "".join(
                map(
                    str,
                    json.loads(
                        Path("experiments/time-strat/order-example.json").read_text()
                    )["puzzle"],
                )
            )
        prefix = encode(text)
        import torch

        cuda = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        mps = torch.backends.mps.is_available()
        device = args.device
        if device == "auto":
            device = "cuda" if cuda else "mps" if mps else "cpu"
        if (device == "cuda" and not cuda) or (device == "mps" and not mps):
            raise ValueError(
                "Requested device unavailable (CUDA requires BF16). Try --device cpu"
            )
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        path = weights(args.model, args.weights, args.cache)
        result = infer(path, prefix, device, args.seed)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    result.update(model=args.model, puzzle=[v for v in prefix[1:-1] if v != 10])
    if args.json:
        print(json.dumps(result))
    else:
        print(f"Sudoku FLM   {args.model} / {device} / seed {args.seed}")
        print("Puzzle                     Prediction")

        def line(values):
            return " | ".join(
                " ".join(
                    str(v) if 1 <= v <= 9 else "." if v == 0 else "?"
                    for v in values[j : j + 3]
                )
                for j in (0, 3, 6)
            )

        for i in range(0, 81, 9):
            if i in (27, 54):
                print("------+-------+------" + "      " + "------+-------+------")
            print(
                line(result["puzzle"][i : i + 9]),
                "    ",
                line(result["prediction"][i : i + 9]),
            )
        print(
            f"Last cell settled at {max(result['finish'])} | {result['steps']} forwards | {result['seconds']} s"
        )
        print(
            "Valid solution"
            if result["valid"]
            else f"Invalid prediction: {result['error']}"
        )
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
