"""Overlapping failure modes on the fixed EMA dev panel only."""

from pathlib import Path
import json
from collections import Counter

root = Path(__file__).resolve().parents[2]
for d in ("easy", "medium", "hard"):
    preds = json.loads(
        (root / f"outputs/benchmark/repro-v1/{d}/samples/step-020000.json").read_text()
    )["predictions"]
    rows = (root / f"data/benchmark/{d}/dev.jsonl").read_text().splitlines()
    counts = Counter()
    for line, p in zip(rows, preds):
        ids = json.loads(line)["input_ids"]
        if p == ids[91:]:
            continue
        counts["wrong"] += 1
        x = [i for i in range(89) if i % 10 != 9]
        counts["clue_changed"] += any(ids[i + 1] and ids[i + 1] != p[i] for i in x)
        counts["malformed"] += p[9::10] != [10] * 8 or any(
            p[i] not in range(1, 10) for i in x
        )
        pairs = [
            (i, j)
            for i in x
            for j in x
            if i < j
            and p[i] == p[j]
            and 1 <= p[i] <= 9
            and (
                i // 10 == j // 10
                or i % 10 == j % 10
                or (i // 30, i % 10 // 3) == (j // 30, j % 10 // 3)
            )
        ]
        counts["duplicate"] += bool(pairs)
        counts["two_blanks"] += any(not ids[i + 1] and not ids[j + 1] for i, j in pairs)
        counts["blank_vs_given"] += any(
            bool(ids[i + 1]) != bool(ids[j + 1]) for i, j in pairs
        )
    print(d, len(preds), dict(counts))
