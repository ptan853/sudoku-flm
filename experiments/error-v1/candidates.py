"""Match early and late cells on puzzle and initial legal candidate count."""

import csv
import json
from pathlib import Path
import numpy as np
from analyze import cells, neighbors, rounds

ids = np.array(
    [
        json.loads(x)["input_ids"]
        for x in Path("data/benchmark/hard/dev.jsonl").read_text().splitlines()
    ]
)
q, y = ids[:, 1 + cells], ids[:, 91 + cells]
depth = rounds(q, y)
early = (depth > 0) & (depth <= 3)
late = (depth < 0) | (depth >= 7)
choices = sum(~(q[:, neighbors] == d).any(2) for d in range(1, 10))
rows = []
for tag in ("R", "K"):
    preds = np.stack(
        [
            np.load(f"outputs/count-v1/{tag}-{s}.npz")["pred"][:, cells]
            for s in (1, 2, 3)
        ]
    )
    right = (preds == y).mean(0)
    for label, mask in [("early", early), ("late", late)]:
        print(tag, label, choices[mask].mean(), right[mask].mean())
    pairs = []
    for num in range(1, 10):
        e = early & (choices == num)
        later = late & (choices == num)
        common = e.any(1) & later.any(1)
        if not common.any():
            continue
        means = [(right * m).sum(1)[common] / m.sum(1)[common] for m in (e, later)]
        pairs.extend(zip(*means))
        rows.append(
            dict(
                model=tag,
                candidates=num,
                matched=len(means[0]),
                early_pct=round(100 * means[0].mean(), 2),
                late_pct=round(100 * means[1].mean(), 2),
            )
        )
    print(tag, len(pairs), np.mean(pairs, axis=0))
with Path(__file__).with_name("candidates.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
