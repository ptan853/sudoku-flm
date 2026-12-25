"""Compare paired Hard dev trajectories. No model or GPU required."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

root = Path("outputs/count-v1")
here = Path(__file__).resolve().parent


def paired(a, b):
    # 3 draws of each of 1000 puzzles. Bootstrap puzzle blocks.
    delta = 100 * (a.mean(axis=0) - b.mean(axis=0))
    rng = np.random.default_rng(2026)
    lower, upper = np.percentile(
        rng.choice(delta, (5000, len(delta))).mean(axis=1), [2.5, 97.5]
    )
    return dict(
        delta_pp=round(delta.mean(), 3),
        low=round(lower, 3),
        high=round(upper, 3),
        gained=int((a & ~b).sum()),
        lost=int((~a & b).sum()),
    )


def evaluate(tag, data):
    answer = data[:, 91:]
    cells = [i for i in range(89) if i % 10 != 9]
    clue = data[:, 1:90][:, cells]
    predictions, correct = [], []
    for seed in [1, 2, 3]:
        path = (
            root / f"{tag}-{seed}.npz"
            if tag != "base"
            else Path(f"outputs/noise-v1/hard/{seed:02}.npz")
        )
        with np.load(path, allow_pickle=False) as f:
            pred = f["pred"]
            assert pred.shape == (1000, 89)
            ok = (pred == answer).all(1)
            assert np.array_equal(ok, f["correct"])
            predictions.append(pred[:, cells])
            correct.append(ok)
    ok = np.stack(correct)
    p = np.stack(predictions)
    # Count each pair once even when it shares both a line and a box.
    duplicates = np.zeros_like(ok)
    for i in range(81):
        for j in range(i):
            if (
                i // 9 == j // 9
                or i % 9 == j % 9
                or (i // 27, i % 9 // 3) == (j // 27, j % 9 // 3)
            ):
                duplicates |= (
                    (clue[:, i] == 0)
                    & (clue[:, j] == 0)
                    & (p[:, :, i] == p[:, :, j])
                    & (p[:, :, i] >= 1)
                    & (p[:, :, i] <= 9)
                )
    stats = dict(
        model=tag,
        seed1=int(ok[0].sum()),
        seed2=int(ok[1].sum()),
        seed3=int(ok[2].sum()),
        mean_pct=round(100 * ok.mean(), 3),
        flip_pct=round(100 * (ok != np.roll(ok, 1, axis=0)).mean(), 3),
        blank_conflict_pct=round(100 * duplicates.mean(), 3),
        changed_clue_pct=round(100 * ((clue != 0) & (p != clue)).any(2).mean(), 3),
    )
    return ok, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", action="store_true")
    shared = parser.parse_args().shared
    tags = ("RSK" if (root / "K.json").exists() else "RS") if shared else "ABPMR"
    dest = here.parent / "rope-v1" if shared else here
    data = np.array(
        [
            json.loads(s)["input_ids"]
            for s in Path("data/benchmark/hard/dev.jsonl").read_text().splitlines()
        ]
    )
    table = []
    ref, stats = evaluate("base", data)
    table.append({**stats, **paired(ref, ref)})
    for tag in tags:
        ok, stats = evaluate(tag, data)
        contrast = paired(ok, ref)
        summary = json.loads((root / f"{tag}.json").read_text())
        assert (
            summary["training"]["step"] == 20000
            and summary["training"]["status"] == "completed"
        )
        assert (
            summary["mode"] == tag
            and len(summary["scores"]) == 3
            and summary["weight"] == ("0" if tag in "RSK" else "0.322407")
        )
        for i, score in enumerate(summary["scores"]):
            assert (
                score["seed"] == i + 1
                and score["correct"] == ok[i].sum()
                and score["baseline"] == ref[i].sum()
            )
            assert (
                score["gain"] == (ok[i] & ~ref[i]).sum()
                and score["lost"] == ((~ok[i]) & ref[i]).sum()
            )
        table.append({**stats, **contrast})
        if tag == tags[0]:
            first = ok
        else:
            print(tag, "vs", tags[0], paired(ok, first))
    with (dest / "dev_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print((dest / "dev_scores.csv").read_text())


if __name__ == "__main__":
    main()
