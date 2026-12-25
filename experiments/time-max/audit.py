"""Recompute all single-head development scores from the saved boards."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sudoku_flm.error_types import summarize

here = Path(__file__).resolve().parent
root = Path("outputs/time-max")
info = json.loads((root / "result.json").read_text())
assert info["seed"] == 1 and info["steps"] == 180 and info["rho"] == 0.001
assert info["parameters"] == 28559116
records = []
with np.load(root / "dev.npz", allow_pickle=False) as data:
    assert np.array_equal(data["max_snap"][:, 0], data["sync_snap"][:, 0])
    for difficulty in ("easy", "medium", "hard"):
        raw = Path(f"data/benchmark/{difficulty}/dev.jsonl").read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(
            (here.parent / "formal-v1" / f"{difficulty}.manifest.json").read_text()
        )
        assert checksum == manifest["splits"]["dev"]["sha256"]
        rows = [json.loads(s)["input_ids"] for s in raw.splitlines()]
        assert len(rows) == 1000
        for mode in ("sync", "max") if difficulty == "hard" else ("max",):
            if difficulty == "hard":
                rec = info["modes"][mode]
                pred = data[mode + "_pred"]
                finish = data[mode + "_finish"]
                assert (
                    finish.shape == (1000, 81)
                    and (finish >= 1).all()
                    and (finish <= 180).all()
                )
                if mode == "sync":
                    assert (finish == 180).all()
                mask = np.arange(89) % 10 != 9
                assert np.array_equal(data[mode + "_snap"][:, -1, :, 0], pred[:, mask])
            else:
                rec = info["cross"][difficulty]
                assert rec["dev_sha256"] == checksum and rec["mode"] == mode
                pred = data[difficulty + "_pred"]
            assert pred.shape == (1000, 89)
            stats = summarize(rows, pred.tolist())
            assert stats["correct"] == rec["correct"]
            print(
                difficulty,
                mode,
                stats["correct"],
                stats["given_wrong"],
                stats["blank_wrong"],
            )
            records.append(
                dict(
                    trained_on="hard",
                    difficulty=difficulty,
                    mode=mode,
                    seed=1,
                    steps=180,
                    **stats,
                    ema=info["ema"],
                )
            )
with (here / "dev.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)

# Exact matches only. This check does not collapse symmetry-equivalent puzzles.
train_questions, train_answers = set(), set()
with Path("data/benchmark/hard/train.jsonl").open() as f:
    for line in f:
        ids = json.loads(line)["input_ids"]
        train_questions.add(bytes(ids[:91]))
        train_answers.add(bytes(ids[91:]))
for difficulty in ("easy", "medium", "hard"):
    with Path(f"data/benchmark/{difficulty}/dev.jsonl").open() as f:
        for line in f:
            ids = json.loads(line)["input_ids"]
            assert bytes(ids[:91]) not in train_questions
            assert bytes(ids[91:]) not in train_answers
