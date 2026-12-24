"""Generate official train/validation splits and a separate development set."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import tomllib

from .board import Layout, validate
from .upstream import REVISION, generator

DIFFICULTIES = ("easy", "medium", "hard")


def settings(profile):
    with Path("configs/data.toml").open("rb") as file:
        cfg = tomllib.load(file)[profile]
    if profile == "benchmark" and (cfg["seed"], cfg["train"], cfg["validation"]) != (
        42,
        48000,
        2000,
    ):
        raise ValueError("Benchmark requires seed 42 and 48000/2000 samples")
    if cfg["dev_seed"] < cfg["seed"] + cfg["train"] + cfg["validation"]:
        raise ValueError("Overlapping seed ranges")
    return cfg


def generate(cfg, difficulty):
    make = generator()
    splits = make(cfg["train"], cfg["validation"], difficulty, cfg["seed"], Layout)
    splits["dev"] = make(cfg["dev"], 0, difficulty, cfg["dev_seed"], Layout)["train"]
    return splits


def audit(folder, cfg, difficulty):
    seen_puzzles, seen_answers = set(), set()
    stats = {}
    for name in ("train", "validation", "dev"):
        digest = hashlib.sha256()
        clues = Counter()
        with (folder / f"{name}.jsonl").open("rb") as file:
            for n, line in enumerate(file, 1):
                digest.update(line)
                row = json.loads(line)
                puzzle, answer = validate(row["input_ids"], row["attention_mask"])
                if puzzle in seen_puzzles or answer in seen_answers:
                    raise ValueError(f"Duplicate puzzle or solution in {name} at {n}")
                seen_puzzles.add(puzzle)
                seen_answers.add(answer)
                clues[str(81 - puzzle.count(0))] += 1
        if clues.total() != cfg[name]:
            raise ValueError(f"Unexpected size for {name}")
        stats[name] = dict(count=clues.total(), clues=clues, sha256=digest.hexdigest())
    return dict(revision=REVISION, difficulty=difficulty, config=cfg, splits=stats)


def prepare(folder, cfg, difficulty):
    if folder.exists():
        raise FileExistsError(f"{folder} already exists. Use check to verify it.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)
        for name, split in generate(cfg, difficulty).items():
            with (stage / f"{name}.jsonl").open("w") as file:
                for ids, mask in zip(
                    split["input_ids"], split["attention_mask"], strict=True
                ):
                    print(
                        json.dumps(
                            dict(input_ids=ids, attention_mask=mask),
                            separators=(",", ":"),
                        ),
                        file=file,
                    )
        manifest = audit(stage, cfg, difficulty)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(folder)


def check(folder, cfg, difficulty):
    if audit(folder, cfg, difficulty) != json.loads(
        (folder / "manifest.json").read_text()
    ):
        raise ValueError(f"Manifest mismatch in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "check"))
    parser.add_argument("--profile", choices=("smoke", "benchmark"), default="smoke")
    parser.add_argument("--difficulty", choices=(*DIFFICULTIES, "all"), default="all")
    args = parser.parse_args()
    cfg = settings(args.profile)
    for difficulty in DIFFICULTIES if args.difficulty == "all" else [args.difficulty]:
        folder = Path("data") / args.profile / difficulty
        if args.action == "generate":
            prepare(folder, cfg, difficulty)
        else:
            check(folder, cfg, difficulty)
        print(f"{folder} OK")
