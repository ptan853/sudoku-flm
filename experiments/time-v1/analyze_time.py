"""Offline analysis of unseen development trajectories and head calibration."""

import csv
import json
import sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "error-v1"))
from analyze import cells, rounds  # noqa: E402


def save(name, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    root = Path("outputs/time-v1")
    info = json.loads((root / "result.json").read_text())
    ids = np.asarray(
        [
            json.loads(line)["input_ids"]
            for line in Path("data/benchmark/hard/dev.jsonl").read_text().splitlines()
        ]
    )
    q, y = ids[:, 1 + cells], ids[:, 91 + cells]
    depth = rounds(q, y)
    groups = dict(
        given=depth == 0,
        early=(depth > 0) & (depth <= 3),
        middle=(depth >= 4) & (depth <= 6),
        late=(depth < 0) | (depth >= 7),
    )
    data = np.load(root / "dev.npz")
    rows = []
    curves = []
    hits = {}
    timing = []
    for mode, r in info["modes"].items():
        pred = data[mode + "_pred"]
        finish = data[mode + "_finish"]
        assert pred.shape == (1000, 89) and finish.shape == q.shape
        assert (finish >= 1).all() and (finish <= 180).all()
        if mode == "sync":
            assert (finish == 180).all()
        hits[mode] = (pred == ids[:, 91:]).all(1)
        assert (
            hits[mode].sum() == r["correct"] and hits[mode][500:].sum() == r["last500"]
        )
        correct = pred[:, cells] == y
        snapshots = data[mode + "_snap"]
        assert np.array_equal(snapshots[:, 0], data["sync_snap"][:, 0])
        assert np.array_equal(pred[:, 9::10], ids[:, 100::10])
        for lower, upper in [(1, 1), (2, 3), (4, 9), (10, 179), (180, 180)]:
            mask = (q == 0) & (finish >= lower) & (finish <= upper)
            timing.append(
                dict(
                    mode=mode,
                    start=lower,
                    end=upper,
                    blanks=int(mask.sum()),
                    wrong=int((mask & ~correct).sum()),
                )
            )
        first = snapshots[:, 0, :, 0] == y
        assert np.array_equal(pred[:, cells], snapshots[:, -1, :, 0])
        print(mode, r)
        for name, m in groups.items():
            done = m & (finish < 180)
            rows.append(
                dict(
                    mode=mode,
                    group=name,
                    count=int(m.sum()),
                    mean_step=round(finish[m].mean(), 2),
                    median_step=np.median(finish[m]),
                    early=int(done.sum()),
                    early_wrong=int((done & ~correct).sum()),
                    correct_pct=round(correct[m].mean() * 100, 3),
                    spoiled=int((m & first & ~correct).sum()),
                    corrected=int((m & ~first & correct).sum()),
                )
            )
        # Compare both scorers on identical sync trajectories. Include all confidence levels.
        if mode == "sync":
            for i, step in enumerate((1, 10, 30, 60, 90, 120, 150, 180)):
                for key, mask in (("blank", q == 0), ("given", q != 0)):
                    target = (snapshots[:, i, :, 0] == y)[mask]
                    for j, method in enumerate(("head", "max"), 1):
                        c = snapshots[:, i, :, j][mask]
                        sure = c >= 0.999
                        order = np.argsort(-c, kind="stable")[: len(c) // 2]
                        curves.append(
                            dict(
                                step=step,
                                group=key,
                                method=method,
                                mean=round(float(c.mean()), 6),
                                accuracy=round(target.mean(), 6),
                                brier=round(float(np.mean((c - target) ** 2)), 6),
                                sure=int(sure.sum()),
                                sure_wrong=int((sure & ~target).sum()),
                                top_half_errors=int((~target[order]).sum()),
                            )
                        )
    save("finish.csv", timing)
    print(
        "max vs sync gains",
        int((hits["max"] & ~hits["sync"]).sum()),
        "losses",
        int((hits["sync"] & ~hits["max"]).sum()),
    )
    save("cells.csv", rows)
    save("calibration.csv", curves)
    for mode in ("sync", "max"):
        print(
            "head vs",
            mode,
            "gains",
            int((hits["head"] & ~hits[mode]).sum()),
            "losses",
            int((~hits["head"] & hits[mode]).sum()),
        )


if __name__ == "__main__":
    main()
