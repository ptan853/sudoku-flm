"""Common final-output benchmark, with validation and each dev draw kept apart."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from audit import names, raw, read, save, sha, here
from sudoku_flm.error_types import summarize


def inputs(d, split):
    path = Path(f"data/benchmark/{d}/{split}.jsonl")
    info = read(here / f"{d}.manifest.json")["splits"][split]
    assert sha(path) == info["sha256"]
    items = [json.loads(line)["input_ids"] for line in path.read_text().splitlines()]
    assert len(items) == info["count"]
    return items


def formal():
    rows = []
    for d in ("easy", "medium", "hard"):
        items = inputs(d, "validation")
        for tag, name in names.items():
            folder = raw / name / d / "validation"
            preds = read(folder / "predictions.json")
            for i, (x, y) in enumerate(zip(items, preds, strict=True)):
                assert y["index"] == i and (x[91:] == y["prediction"]) == y["correct"]
            stats = summarize(items, [p["prediction"] for p in preds])
            expected = read(folder / "result.json")
            assert (
                stats["correct"] == expected["correct"]
                and expected["seed"] == 1
                and expected["steps"] == 180
            )
            rows.append(dict(difficulty=d, model=tag, seed=1, **stats))
    save("errors.csv", rows)


def development():
    rows = []
    for d in ("easy", "medium", "hard"):
        items = inputs(d, "dev")
        for tag in (
            ["FLM", "A", "B", "P", "M", "S", "R", "K"] if d == "hard" else ["FLM"]
        ):
            for seed in range(1, 21 if tag == "FLM" else 4):
                path = (
                    Path(f"outputs/noise-v1/{d}/{seed:02}.npz")
                    if tag == "FLM"
                    else Path(f"outputs/count-v1/{tag}-{seed}.npz")
                )
                with np.load(path, allow_pickle=False) as f:
                    pred = f["pred"]
                    assert pred.shape == (1000, 89)
                    assert np.array_equal(
                        f["correct"], (pred == np.asarray(items)[:, 91:]).all(1)
                    )
                    stats = summarize(items, pred.tolist())
                    rows.append(dict(difficulty=d, model=tag, seed=seed, **stats))
    for exp in ("time-v1", "time-beta", "time-max"):
        folder = Path("outputs") / exp
        if not (folder / "dev.npz").exists():
            continue
        rec = read(folder / "result.json")
        assert rec["seed"] == 1 and rec["steps"] == 180
        with np.load(folder / "dev.npz", allow_pickle=False) as f:
            for mode, v in rec["modes"].items():
                stats = summarize(inputs("hard", "dev"), f[mode + "_pred"].tolist())
                assert stats["correct"] == v["correct"]
                rows.append(
                    dict(difficulty="hard", model=exp + "-" + mode, seed=1, **stats)
                )
    strat = Path("outputs/time-strat/hard-dev.npz")
    if strat.exists():
        with np.load(strat, allow_pickle=False) as f:
            stats = summarize(inputs("hard", "dev"), f["pred"].tolist())
            rows.append(
                dict(difficulty="hard", model="time-strat-max", seed=1, **stats)
            )
    out = here.parent / "error-v1"
    for name, records in (
        ("dev_by_seed", rows),
        (
            "hard_seed1",
            [r for r in rows if r["seed"] == 1 and r["difficulty"] == "hard"],
        ),
    ):
        with (out / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    if p.parse_args().dev:
        development()
    else:
        formal()
