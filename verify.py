"""Recompute the 15 official scores directly from the release's audit.zip."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
RUNS = ("repro-v1", "rope-v1", "rope-blank", "time-strat", "time-max")


def score(rows, answers):
    if len(rows) != len(answers):
        raise ValueError("Prediction count mismatch")
    correct = 0
    for i, (row, answer) in enumerate(zip(rows, answers, strict=True)):
        pred = row["prediction"]
        if row["index"] != i or len(pred) != 89 or len(answer) != 89:
            raise ValueError(f"Invalid record at puzzle {i}")
        correct += pred == answer
    return correct


def expected_counts():
    root = ROOT / "experiments"
    with (root / "formal-v1/results.csv").open() as fp:
        keys = dict(zip(("FLM", "R", "K"), RUNS[:3], strict=True))
        counts = {
            (r["difficulty"], keys[r["model"]]): int(r["correct"])
            for r in csv.DictReader(fp)
        }
    for run in RUNS[3:]:
        with (root / run / "results.csv").open() as fp:
            for row in csv.DictReader(fp):
                counts[row["difficulty"], run] = int(row["correct"])
    return counts


def verify(path):
    expected = expected_counts()
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("Duplicate archive entries")
        for line in z.read("outputs/submission.sha256").decode().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"Corrupt archive member: {name}")
        for d in ("easy", "medium", "hard"):
            manifest = ROOT / f"experiments/formal-v1/{d}.manifest.json"
            digest = json.loads(manifest.read_text())["splits"]["validation"]["sha256"]
            raw = z.read(f"outputs/references/{d}.jsonl")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Validation split mismatch: {d}")
            answers = [json.loads(line)["input_ids"][91:] for line in raw.splitlines()]
            if len(answers) != 2000:
                raise ValueError(f"Unexpected validation size: {d}")
            for run in RUNS:
                base = f"outputs/benchmark/{run}/{d}/validation"
                count = score(json.loads(z.read(f"{base}/predictions.json")), answers)
                result = json.loads(z.read(f"{base}/result.json"))
                fields = dict(
                    difficulty=d,
                    split="validation",
                    data=digest,
                    steps=180,
                    updates=20000,
                    seed=1,
                    count=2000,
                    correct=count,
                )
                if (
                    any(result[k] != v for k, v in fields.items())
                    or count != expected[d, run]
                    or abs(result["accuracy_percent"] - count / 20) > 1e-8
                ):
                    raise ValueError(f"Result mismatch: {d}/{run}")
                print(f"{d:6}  {run:11}  {count}/2000  {count / 20:6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=ROOT / "audit.zip")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error("Use audit.zip from the full submission (v1.5 or newer).")
    verify(args.archive)
