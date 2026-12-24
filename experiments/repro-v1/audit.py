"""Independently recompute final results from raw outputs and frozen JSONL."""

import csv
import hashlib
import json
from pathlib import Path
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RULES = tomllib.loads((ROOT / "configs/benchmark.toml").read_text())


def read(path):
    return json.loads(path.read_text())


def check(difficulty):
    root = ROOT / "outputs/benchmark/repro-v1" / difficulty
    data = ROOT / "data/benchmark" / difficulty
    result = read(root / "validation/result.json")
    train = read(root / "cost.json")
    run = read(root / "run.json")
    manifest = read(data / "manifest.json")
    if (
        run["data"] != manifest
        or run["protocol"] != RULES["protocol"]
        or run["baseline"] != RULES["baseline"]
    ):
        raise ValueError("Experiment configuration drift")
    for name, stats in manifest["splits"].items():
        with (data / f"{name}.jsonl").open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != stats["sha256"]:
                raise ValueError(f"Modified split: {name}")
    if (
        result["split"],
        result["difficulty"],
        result["updates"],
        result["steps"],
        result["count"],
        result["seed"],
        result["batch"],
        result["parameters"],
    ) != ("validation", difficulty, 20000, 180, 2000, 1, 64, 28559116):
        raise ValueError("Unexpected evaluation settings")
    if (
        result["data"] != manifest["splits"]["validation"]["sha256"]
        or train["step"] != 20000
        or train["status"] != "completed"
    ):
        raise ValueError("Incomplete run")
    predictions = read(root / "validation/predictions.json")
    correct = 0
    with (data / "validation.jsonl").open() as source:
        for i, (pred, line) in enumerate(zip(predictions, source, strict=True)):
            answer = json.loads(line)["input_ids"][91:]
            hit = pred["prediction"] == answer
            if (
                pred["index"] != i
                or len(pred["prediction"]) != 89
                or hit != pred["correct"]
            ):
                raise ValueError(f"Invalid prediction at {i}")
            correct += hit
    if (
        len(predictions) != 2000
        or correct != result["correct"]
        or 100 * correct / 2000 != result["accuracy_percent"]
    ):
        raise ValueError("Score mismatch")
    with (root / "metrics.csv").open() as f:
        logs = list(csv.DictReader(f))
    if [int(row["step"]) for row in logs] != [1, *range(10, 20001, 10)]:
        raise ValueError("Unexpected step history")
    paper = RULES["paper_percent"][difficulty]
    hours = train["system/gpu_hours"] + result["eval_gpu_hours"]
    return dict(
        difficulty=difficulty,
        parameters=result["parameters"],
        updates=result["updates"],
        correct=correct,
        count=len(predictions),
        percent=correct / 20,
        paper_percent=paper,
        delta_pp=round(correct / 20 - paper, 2),
        gpu=result["gpu"],
        train_hours=round(train["system/gpu_hours"], 6),
        eval_hours=round(result["eval_gpu_hours"], 6),
        gpu_hours=round(hours, 6),
        estimated_cny=round(hours * train["hourly_cny"], 4),
        sampling_seconds=round(result["sampling_seconds"], 3),
        peak_gib=round(max(float(row["system/peak_allocated_gib"]) for row in logs), 3),
        checkpoint_sha256=result["checkpoint"],
    )


if __name__ == "__main__":
    results = [check(d) for d in RULES["protocol"]["difficulties"]]
    with (HERE / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print((HERE / "results.csv").read_text())
