"""Measure dispersion of cell errors on the fixed 64-item EMA development probe."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments/error-v1").resolve()))
from analyze import np, cells, neighbors, rounds  # noqa: E402

data = np.asarray(
    [
        json.loads(x)["input_ids"]
        for x in Path("data/benchmark/hard/dev.jsonl").read_text().splitlines()[:64]
    ]
)
q, y = data[:, 1 + cells], data[:, 91 + cells]
depth = rounds(q, y)
for k in map(int, sys.argv[1:]):
    for tag, name in (("R", "rope-v1"), ("K", "rope-blank"), ("T", "time-v1")):
        row = json.loads(
            Path(
                f"outputs/benchmark/{name}/hard/samples/step-{k:03}000.json"
            ).read_text()
        )
        pred = np.array(row["predictions"])[:, cells]
        miss = (pred != y) & (q == 0)
        bad = miss.sum(1)
        dupe = (
            (pred[:, neighbors] == pred[:, :, None])
            & (q[:, neighbors] == 0)
            & (q == 0)[:, :, None]
        )
        clash = (
            (pred[:, neighbors] == pred[:, :, None])
            & (q[:, neighbors] != 0)
            & (q == 0)[:, :, None]
        )
        print(
            k,
            tag,
            *[
                int(x)
                for x in (
                    (bad == 0).sum(),
                    ((bad > 0) & (bad <= 3)).sum(),
                    ((bad >= 4) & (bad <= 9)).sum(),
                    (bad >= 10).sum(),
                    bad.sum(),
                    dupe.any(2).any(1).sum(),
                    clash.any(2).any(1).sum(),
                    (miss & (depth > 0) & (depth <= 3)).sum(),
                    (miss & ((depth < 0) | (depth >= 7))).sum(),
                )
            ],
        )
