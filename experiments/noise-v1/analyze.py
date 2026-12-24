"""Audit saved predictions, count same-puzzle disagreements, and export summaries."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(k, n):
    # All unordered pairs of different draws, within the same puzzle.
    return 100 * 2 * k * (n - k) / (n * (n - 1))


def main():
    here = Path(__file__).resolve().parent
    base = here.parents[1]
    summary, counts, seeds = [], [], []
    for row in csv.DictReader((here.parent / "repro-v1/results.csv").open()):
        d = row["difficulty"]
        raw = base / "outputs/noise-v1" / d
        data = (base / "data/benchmark" / d / "dev.jsonl").read_bytes()
        truth = np.array([json.loads(x)["input_ids"][91:] for x in data.splitlines()])
        assert truth.shape == (1000, 89)
        all_correct, seconds = [], 0
        for seed in range(1, 21):
            with np.load(raw / f"{seed:02}.npz", allow_pickle=False) as f:
                assert int(f["seed"]) == seed
                assert str(f["data"]) == hashlib.sha256(data).hexdigest()
                assert str(f["checkpoint"]) == row["checkpoint_sha256"]
                pred = f["pred"]
                assert pred.shape == truth.shape
                correct = (pred == truth).all(axis=1)
                assert np.array_equal(f["correct"], correct)
                seconds += float(f["seconds"])
                all_correct.append(correct)
                seeds.append(dict(difficulty=d, seed=seed, correct=int(correct.sum()),
                                  sampling_seconds=round(float(f["seconds"]), 3)))
        a = np.stack(all_correct)
        if d == "hard":
            b = a[:3, :320]
            print("prior Hard check", b.sum(1), (b[1:] != b[0]).sum(1))
        k = a.sum(0)
        hist = np.bincount(k, minlength=21)
        flip = summarize(k, 20)
        acc = a.mean(1) * 100
        # Resample puzzles, keeping the 20 observations of a puzzle together.
        rng = np.random.default_rng(42)
        lo, hi = np.percentile(rng.choice(flip, size=(5000, 1000)).mean(1), [2.5, 97.5])
        stats = dict(difficulty=d, mean_accuracy=round(acc.mean(), 3),
                     min_accuracy=round(acc.min(), 2), max_accuracy=round(acc.max(), 2),
                     all_correct=int(hist[-1]), mixed=int(hist[1:-1].sum()),
                     all_wrong=int(hist[0]), pair_flip_pct=round(flip.mean(), 3),
                     ci_low=round(lo, 2), ci_high=round(hi, 2),
                     sampling_seconds=round(seconds, 2))
        print(stats)
        summary.append(stats)
        counts.extend(dict(difficulty=d, successes=i, puzzles=int(v)) for i, v in enumerate(hist))
        save(raw / "puzzles.csv", [dict(index=i, successes=int(v),
                    hits="".join(map(str, a[:, i].astype(int)))) for i, v in enumerate(k)])
    save(here / "summary.csv", summary)
    save(here / "histogram.csv", counts)
    save(here / "seeds.csv", seeds)


if __name__ == "__main__":
    main()
