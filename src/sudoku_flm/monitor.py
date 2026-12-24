"""Sudoku development metrics and append-only training records."""

import csv
import json
from pathlib import Path

from .board import Layout, MASK, validate

FIELDS = (
    "train/loss",
    "train/lr",
    "train/grad_norm",
    "train/steps_per_sec",
    "system/peak_allocated_gib",
    "system/gpu_hours",
    "system/estimated_cny",
    "dev/loss",
    "dev/exact_match",
    "dev/cell_accuracy",
    "dev/clue_consistency",
    "dev/valid_rate",
    "dev/avg_errors",
    "dev/count",
)


def score(rows, predictions):
    """Score raw tokens without correcting invalid separator or digit predictions."""
    correct = legal = blanks = errors = clues = preserved = 0
    for row, answer in zip(rows, predictions, strict=True):
        if len(answer) != Layout.seq_len:
            raise ValueError("Expected 89 output tokens")
        target = row[Layout.prompt_len :]
        correct += answer == target
        for i, token in enumerate(answer):
            if i % 10 == 9:
                continue
            given = row[i + 1]
            if given:
                clues += 1
                preserved += token == given
            else:
                blanks += 1
                errors += token != target[i]
        try:
            # Legality measures the grid independently of whether clues were copied.
            validate(
                [11] + [10 if i % 10 == 9 else 0 for i in range(89)] + [11] + answer,
                MASK,
            )
        except ValueError:
            continue
        legal += 1
    n = len(rows)
    return {
        "dev/exact_match": correct / n,
        "dev/cell_accuracy": 1 - errors / blanks,
        "dev/clue_consistency": preserved / clues,
        "dev/valid_rate": legal / n,
        "dev/avg_errors": errors / n,
        "dev/count": n,
    }


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def record(folder, writer, step, values):
    path = folder / "metrics.csv"
    with path.open("a", newline="") as f:
        csv_out = csv.DictWriter(f, fieldnames=("step", *FIELDS))
        if f.tell() == 0:
            csv_out.writeheader()
        csv_out.writerow({"step": step, **values})
    for name, value in values.items():
        writer.add_scalar(name, value, step)
    writer.flush()
